"""Small CUDA driver interface. Only imported by the optional FP32 backend."""

import ctypes
import hashlib
import os
import tempfile
import weakref
from functools import lru_cache
from pathlib import Path

import torch
from cuda.bindings import driver, nvrtc


def _check(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA error {status}")
    return values[0] if values else None


def _binary_path(source, options):
    """Use a private per-user cache. A read-only home must not block training."""

    if os.getenv("TORCHNEP_CUDA_CACHE") == "0":
        return None
    try:
        from cuda.bindings import __version__

        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        if not root.is_absolute():
            return None
        folder = root / "torchnep_qnep" / "cuda"
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        if os.name == "posix":
            info = folder.stat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                return None
        version = (__version__, nvrtc.nvrtcVersion()[1:], driver.cuDriverGetVersion()[1:])
        key = hashlib.sha256(repr(version).encode() + b"\0".join(options) + b"\0" + source)
        return folder / (key.hexdigest() + ".cubin")
    except (ImportError, OSError, RuntimeError):
        return None


def _write_binary(path, binary):

    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            tmp = Path(temp) / "kernel"
            tmp.write_bytes(hashlib.sha256(binary).digest() + binary)
            tmp.replace(path)
    except OSError:
        pass


@lru_cache(maxsize=8)
def _compile(arch, defines, extra):

    source = (
        b"\n".join(Path(__file__).with_name(f).read_bytes() for f in ("fast.cu", "step.cu"))
        + extra.encode()
    )
    args = [
        b"--std=c++17",
        f"--gpu-architecture=sm_{arch}".encode(),
        *(f"-D{k}={v}".encode() for k, v in defines),
    ]
    path = _binary_path(source, args)
    if path is not None:
        try:
            data = path.read_bytes()
            if len(data) > 32 and hashlib.sha256(data[32:]).digest() == data[:32]:
                return data[32:]
        except OSError:
            pass
    prog = _check(nvrtc.nvrtcCreateProgram(source, b"fast.cu", 0, [], []))
    try:
        if int(nvrtc.nvrtcCompileProgram(prog, len(args), args)[0]):
            log = b" " * _check(nvrtc.nvrtcGetProgramLogSize(prog))
            _check(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace"))
        binary = b" " * _check(nvrtc.nvrtcGetCUBINSize(prog))
        _check(nvrtc.nvrtcGetCUBIN(prog, binary))
        if path is not None:
            _write_binary(path, binary)
        return binary
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


def _unload(device, module):
    with torch.cuda.device(device):
        driver.cuModuleUnload(module)


def _sum_threads(model):
    # Each block handles one atom. Two components per thread keep
    # the number of active blocks high for medium-sized expansions.
    channels = model.n_max_angular + 1
    width = model.num_lm * channels
    return 96 if 5 <= channels <= 8 and 128 < width <= channels * 32 else 128


def _launch_sizes(model, atoms):
    # The corresponding shared arrays in the CUDA source must use the
    # same block widths. Keep 128-pair coefficient tiles for wide bases.
    narrow = (model.n_max_angular + 1) * (model.basis_size_angular + 1) <= 64
    return dict(
        SUM_THREADS=_sum_threads(model),
        TILE_THREADS=32 if narrow else 128,
        CENTER_THREADS=96,
        FIT_THREADS=288 if model.dim <= 64 else 128,
        LOSS_THREADS=384 if atoms > 256 else 128,
    )


def compile_model(arch, model, atoms):
    defines = dict(
        A=atoms,
        NR=model.n_max_radial + 1,
        NA=model.n_max_angular + 1,
        KR=model.basis_size_radial + 1,
        KA=model.basis_size_angular + 1,
        M=model.num_lm,
        DIM=model.dim,
        NH=model.num_neurons,
        NT=model.num_types,
        NHEADS=2 if model.charge_mode else 1,
        **_launch_sizes(model, atoms),
    )
    return _compile(
        arch,
        tuple(defines.items()),
        _polynomials(model) + _harmonic_derivatives(model) + _harmonic_values(model),
    )


class Kernels:
    def __init__(self, device, model, atoms):
        self.device = device
        sizes = _launch_sizes(model, atoms)
        self.sum_threads = sizes["SUM_THREADS"]
        self.blocks = {
            "sum_ang": self.sum_threads,
            "tiles_ang": sizes["TILE_THREADS"],
            "frame_loss": sizes["LOSS_THREADS"],
            "center_force": sizes["CENTER_THREADS"],
            "center_back": sizes["CENTER_THREADS"],
            "fitting_fwd": sizes["FIT_THREADS"],
            "fitting_back": sizes["FIT_THREADS"],
            "radial": 64,
            "radial_direction": 256,
            "radial_weights": 320,
            "angular": 128,
            "moment_ang": 224,
            "edge_sum": 192,
            "force_ang": 96,
            "adjoint_ang": 64,
            "response_back": 96,
        }
        with torch.cuda.device(device):
            arch = "%d%d" % torch.cuda.get_device_capability(device)
            self.module = _check(driver.cuModuleLoadData(compile_model(arch, model, atoms)))
            weakref.finalize(self, _unload, device, self.module).atexit = False
            self.functions = {}

    def __call__(self, name, size, frames, *args):
        block = self.blocks.get(name, 128)
        with torch.cuda.device(self.device):
            if name not in self.functions:
                self.functions[name] = _check(
                    driver.cuModuleGetFunction(self.module, name.encode())
                )

            def pointer(tensor):
                if tensor is None:
                    return None
                if (
                    not tensor.is_contiguous()
                    or tensor.dtype not in (torch.float32, torch.int32)
                    or tensor.device.index != torch.cuda.current_device()
                ):
                    raise ValueError(
                        f"{name} needs contiguous FP32 or int32 tensors on {self.device}"
                    )
                return tensor.data_ptr()

            def pack(arg):
                if isinstance(arg, int):
                    return ctypes.c_int(arg)
                if isinstance(arg, float):
                    return ctypes.c_float(arg)
                if isinstance(arg, tuple):
                    # Pass the NetworkWeights pointer table as a struct by value.
                    return (ctypes.c_void_p * len(arg))(*(pointer(t) for t in arg))
                return ctypes.c_void_p(pointer(arg))

            params = [pack(x) for x in args]
            pointers = (ctypes.c_void_p * len(params))(*(ctypes.addressof(p) for p in params))
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _check(
                driver.cuLaunchKernel(
                    self.functions[name],
                    (size + block - 1) // block,
                    frames,
                    1,
                    block,
                    1,
                    1,
                    0,
                    stream,
                    ctypes.addressof(pointers),
                    0,
                )
            )


def _invariants(model):
    """Polynomial terms in TorchNEP descriptor order, within one n channel."""
    from torchnep.constants import C3B, C4B, C5B, C4B2, Q123_TERMS, Q233_TERMS, Q134_TERMS

    for l in range(1, model.l_max_3b + 1):
        first = l * l - 1
        yield [(C3B[i] * (1 if i == first else 2), (i, i)) for i in range(first, l * (l + 2))]
    if model.has_q_222:
        a, b, c, d, e = C4B
        yield [
            (a, (3, 3, 3)),
            (b, (3, 4, 4)),
            (b, (3, 5, 5)),
            (c, (3, 6, 6)),
            (c, (3, 7, 7)),
            (d, (6, 5, 5)),
            (-d, (6, 4, 4)),
            (e, (4, 5, 7)),
        ]
    if model.has_q_1111:
        a, b, c = C5B
        yield [
            (a, (0, 0, 0, 0)),
            (b, (0, 0, 1, 1)),
            (b, (0, 0, 2, 2)),
            (c, (1, 1, 1, 1)),
            (2 * c, (1, 1, 2, 2)),
            (c, (2, 2, 2, 2)),
        ]
    if model.has_q_112:
        a, b, c, d, e = C4B2
        yield [
            (a, (0, 0, 3)),
            (b, (0, 1, 4)),
            (b, (0, 2, 5)),
            (c, (3, 1, 1)),
            (c, (3, 2, 2)),
            (d, (6, 1, 1)),
            (-d, (6, 2, 2)),
            (e, (1, 2, 7)),
        ]
    for enabled, terms in (
        (model.has_q_123, Q123_TERMS),
        (model.has_q_233, Q233_TERMS),
        (model.has_q_134, Q134_TERMS),
    ):
        if enabled:
            yield terms


def _groups(model):
    """Group channels sharing a spherical harmonic. Different groups can
    write separate gradient ranges without atomics."""
    groups = []
    for channel, terms in enumerate(_invariants(model)):
        lm = {k for _, indices in terms for k in indices}
        channels = {channel: terms}
        keep = []
        for old, sub in groups:
            if old & lm:
                lm |= old
                channels.update(sub)
            else:
                keep.append((old, sub))
        groups = keep + [(lm, channels)]
    return groups


def _group_code(lm, channels):
    # Differentiate each monomial once for the descriptor gradient and
    # twice for the Hessian-vector product through the analytical force.
    desc, grad, back = [], [], []
    for channel, terms in sorted(channels.items()):
        for c, indices in terms:

            def product(*skip):
                return f"({c:.12e}f)" + "".join(
                    f"*x[{k}*NA]" for i, k in enumerate(indices) if i not in skip
                )

            desc.append(f"y[{channel}]+={product()};")
            for i, k in enumerate(indices):
                grad.append(f"z[{k}]+=p[{channel}]*{product(i)};")
                back.append(f"y[{channel}]+=v[{k}*NA]*{product(i)};")
                for j, l in enumerate(indices):
                    if i != j:
                        back.append(f"z[{k}]+=p[{channel}]*v[{l}*NA]*{product(i,j)};")
    load = "".join(f"p[{k}]=fp[base+{k}*NA];" for k in channels)
    store = "".join(f"output[base+{k}*NA]=y[{k}];" for k in channels)
    dz = "".join(
        f"ds[offset+{k}*NA]=mode==3 ? dw[offset+{k}*NA]+z[{k}] : z[{k}];" for k in sorted(lm)
    )
    return f"""
    if(mode==0) {{
        {"".join(desc)}
    }} else {{
        {load}
        if(mode==1 || mode==3) {{
            {"".join(grad)}
        }} else {{
            F v=dw+offset;
            {"".join(back)}
        }}
        {dz}
    }}
    if(mode==0 || mode==2) {{ {store} }}
    return;
"""


def _polynomials(model):
    groups = _groups(model)
    code = "".join(
        f"if(group=={t}) {{ {_group_code(lm,channels)} }}"
        for t, (lm, channels) in enumerate(groups)
    )
    return f"""
KERNEL angular(F s,F fp,F dw,float* output,float* ds,int mode,int packed) {{
    int blocks=(A*NA+31)/32;
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;int r=(warp%blocks)*32+threadIdx.x%32;
    int group=warp/blocks;
    if(r>=A*NA) return;
    int i=blockIdx.y*A*NA+r;
    int base=(i/NA)*(packed?DIM:DIM-NR)+(packed?NR:0)+i%NA;
    int offset=(i/NA)*M*NA+i%NA;
    F x=s+offset;
    float p[(DIM-NR)/NA], y[(DIM-NR)/NA]={{}}, z[M]={{}};
    {code}
}}
"""


def _harmonic_derivatives(model):
    """Emit the gradients of the real harmonics in TorchNEP order.

    Each component is a z polynomial times Re or Im of (x + iy)**m.
    Projecting onto the tangent plane once per pair avoids storing three
    extra columns per harmonic in the type-sorted pair table.
    """
    from torchnep.constants import Z_COEFFICIENT

    lines = [
        "__device__ __forceinline__ void gradients(float x,float y,float z,float3* d) {",
        "float r0=1.f, i0=0.f, z0=1.f;",
    ]
    for l in range(1, model.l_max_3b + 1):
        p = l - 1
        lines.append(f"float r{l}=x*r{p}-y*i{p},i{l}=x*i{p}+y*r{p},z{l}=z*z{p};")
    idx = 0
    for l in range(1, model.l_max_3b + 1):
        for m in range(l + 1):
            values = Z_COEFFICIENT[l][m]
            z = " + ".join(f"({float(c):.10e}f)*z{k}" for k, c in enumerate(values) if c) or "0.f"
            dz = (
                " + ".join(f"({float(c*k):.10e}f)*z{k-1}" for k, c in enumerate(values) if k and c)
                or "0.f"
            )
            lines.append(f"{{ float f=({z})*{m}.f, g={dz};")
            if m:
                lines.append(f"d[{idx}]=make_float3(f*r{m-1},-f*i{m-1},g*r{m});")
                lines.append(f"d[{idx+1}]=make_float3(f*i{m-1},f*r{m-1},g*i{m});")
                idx += 2
            else:
                lines.append(f"d[{idx}]=make_float3(0,0,g);")
                idx += 1
            lines.append("}")
    return "\n".join(lines) + "}\n"


def _harmonic_values(model):
    """Match the FP32 arithmetic of angular_basis, including separate
    multiplies in the complex powers. Recompute short expansions
    instead of duplicating them in the center and pair tables.
    """
    if model.num_lm > 32:
        return ""
    from torchnep.constants import Z_COEFFICIENT

    lines = [
        "__device__ __forceinline__ void values(float x,float y,float z,float *h){",
        "float r0=1.f,i0=0.f,z0=1.f;",
    ]
    for l in range(1, model.l_max_3b + 1):
        p = l - 1
        lines.append(
            f"float r{l}=__fmul_rn(x,r{p})-__fmul_rn(y,i{p}),"
            f"i{l}=__fmul_rn(x,i{p})+__fmul_rn(y,r{p}),z{l}=z*z{p};"
        )
    idx = 0
    for l in range(1, model.l_max_3b + 1):
        for m in range(l + 1):
            z = "+".join(
                f"__fmul_rn({float(c):.10e}f,z{i})" for i, c in enumerate(Z_COEFFICIENT[l][m]) if c
            )
            lines.append(f"h[{idx}]=({z})*r{m};")
            idx += 1
            if m:
                lines.append(f"h[{idx}]=({z})*i{m};")
                idx += 1
    return "\n".join(lines) + "}\n"
