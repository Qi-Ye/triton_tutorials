import torch
import triton
import triton.language as tl
DEVICE = torch.device(f'cuda:{torch.cuda.current_device()}')


@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    PIP = tl.program_id(0)
    # vec of length 256
    # BLOCK_SIZE 64
    # PID 0 might process elements [0:64]
    # PID 1 might process elements [64:128]

    block_start = PIP * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # load data from DRAM/VRAM/HBM to SRAM/on-chip memory
    x = tl.load(x_ptr + offsets, mask=mask, other=None) #shape (BLOCK_SIZE, )
    y = tl.load(y_ptr + offsets, mask=mask, other=None)
    # element-wise addition
    output = x + y
    # write back to DRAM/VRAM/HBM
    tl.store(output_ptr + offsets, output, mask=mask)

def add(x, y):
    # pre-allocate output tensor
    output = torch.empty_like(x)

    #check tensors are on same device
    assert x.device == DEVICE and y.device == DEVICE, "Input tensors must be on the same device as the kernel."

    # defining our launch grid
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),) #(4, )
    #cdiv(m, n) = (m + (n - 1)) // n

    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)

    return output
def test_add_kernel(size, atol=1e-3, rtol=1e-3, device=DEVICE):
    # create test data
    torch.manual_seed(0)
    x = torch.randn(size, device=DEVICE)
    y = torch.randn(size, device=DEVICE)
    # run triton kernel & pytorch equilalent
    z_triton = add(x, y)
    z_ref = x + y
    # compare results
    torch.testing.assert_close(z_triton, z_ref, atol=atol, rtol=rtol)
    print("Test passed!")

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],  # argument names to use as an x-axis for the plot
        x_vals=[2**i for i in range(12, 28, 1)],  # argument values to use as an x-axis for the plot
        x_log=True,  # whether to plot the x-axis in log scale
        line_arg="provider",  # argument name whose value corresponds to a different line in the plot
        line_vals=["triton", "torch"],  # argument values corresponding to different lines
        line_names=["Triton", "Torch"],  # label names for the lines
        styles=[("green", "-"), ("blue", "-")],  # line styles for the lines
        ylabel="GB/s",
        plot_name="vector_add",  # name of the plot to use for saving; also used as a title for the plot
        args={},
    )
)
def benchmark(size,provider):
    # create test data
    torch.manual_seed(0)
    x = torch.randn(size, device=DEVICE, dtype=torch.float32)
    y = torch.randn(size, device=DEVICE, dtype=torch.float32)

    quantiles = [0.5, 0.05, 0.95]
    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)
    else:
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)

    gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(min_ms), gbps(max_ms)
if __name__ == "__main__":
    # always run unit-tests
    test_add_kernel(size=4096)
    test_add_kernel(size=4097)
    test_add_kernel(size=98432)
    import sys
    if (len(sys.argv) > 1 and sys.argv[1] == "--benchmark"):
        # run benchmarks
        benchmark.run(save_path=".", print_data=True)
