"""
- reduce memory reads/writes by fusing
- how to get GPU specifications
- some more details on GPU architecture
- how to define meta-parameters using heuristics and GPU-specific attributes
- more about masking and how to choose the value of extra masked out entries
"""

import torch
import triton
import triton.language as tl

DEVICE = torch.device(f'cuda:{torch.cuda.current_device()}')

# step 1
def naive_softmax(x):
    #assume input size (M, N)

    #reads MN elements and writes M elements
    x_max = x.max(dim=1)[0] #shape (M, )
    # read MN + M, subtraction is MN flops, write MN elements
    z = x - x_max[:, None] #shape (M, N) - shape (M, 1) = shape (M, N)
    # read MN elements and writing MN elements
    numerator = torch.exp(z) #shape (M, N)
    # read MN elements, then MN flops, write M elements
    denominator = numerator.sum(dim=1) #shape (M, N) -> shape (M, )
    # read MN + M, division is MN flops, write MN elements
    output = numerator / denominator[:, None] #shape (M, N) / shape (M, 1) = shape (M, N)

    #int total we did 8MN + 4M memory operations
    return output

# step 4
@triton.jit
def _softmax_kernel(
    input_ptr, output_ptr,
    input_row_stride, output_row_stride,
    n_rows, n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    # shape (M, N)
    # BLOCK_SIZE = next power of 2 bigger than N
    PID = tl.program_id(0)

    row_step = tl.num_programs(0) # number of programs launched
    # if 4 programs, then row_step = 4
    # if n_rows = 6
    # pid 0 would get row 0
    # pid 1 row 1
    # pid 2 row 2
    # pid 3 row 3
    # once they're done with their first assigned rows
    # pid 0 += row_step so now it gets row 4
    # pid 1 += row_step so now it gets row 5

    for row_idx in tl.range(PID, n_rows, row_step, num_stages=num_stages):
        row_start_ptr = input_ptr + row_idx * input_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        mask = col_offsets < n_cols

        # load data from DRAM/VRAM/HBM to SRAM/on-chip memory
        row = tl.load(input_ptrs, mask=mask, other=float('-inf')) #shape (BLOCK_SIZE, ) which is roughly  shape (n_cols)
        row_minus_max = row - tl.max(row, axis=0) #shape (BLOCK_SIZE, ) - (1, ) = shape (BLOCK_SIZE, )
        numerator = tl.exp(row_minus_max) #shape (BLOCK_SIZE, )
        denominator = tl.sum(numerator, axis=0) #shape (1, )
        softmax_output = numerator / denominator #shape (BLOCK_SIZE, ) / shape (1, ) = shape (BLOCK_SIZE, )

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        tl.store(output_row_start_ptr + col_offsets, softmax_output, mask=mask)
# step 3
properties = triton.runtime.driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties["multiprocessor_count"]
NUM_REGS = properties["max_num_regs"] #per SM
TOTAL_SRAM_PER_SM = properties["max_shared_mem"]
WARP_SIZE = properties["warpSize"]

def softmax(x):
    assert x.ndim == 2
    assert x.is_contiguous()
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    num_stages = 4 if TOTAL_SRAM_PER_SM >200_000 else 2

    y = torch.empty_like(x)
    kernel = _softmax_kernel.warmup(
        x, y,
        x.stride(0), y.stride(0),
        n_rows, n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_stages=num_stages,
        num_warps=num_warps,
        grid=(1,)
    )
    kernel._init_handles()
    n_regs_per_program = kernel.n_regs
    sram_needed_per_program = kernel.metadata.shared

    reg_occupancy = NUM_REGS // (n_regs_per_program * num_warps * num_warps)
        # NUM_REGS = 65536
        #each program might use
            # n_regs_per_program = 32
            # WARPS_SIZE = 32
            # num_warps = 8
        # so each program needs (n_regs_per_program * WARP_SIZE * num_warps) = 32 * 32 * 8 = 8192 registers total
        # 65536 // (32 * 32 * 8) = 8 programs can run concurrently on a single SM
    sram_occupancy = TOTAL_SRAM_PER_SM // sram_needed_per_program
    programs_per_sm = min(reg_occupancy, sram_occupancy)
    num_programs = min(NUM_SM * programs_per_sm, n_rows)
    grid = (num_programs,1,1)

    kernel[grid](
        x, y,
        x.stride(0), y.stride(0),
        n_rows, n_cols,
        BLOCK_SIZE,
        num_stages
    )
    return y
    
# step 2
def test_softmax_kernel(size: tuple, atol=1e-3, rtol=1e-3, device=DEVICE):
    assert type(size) is tuple and len(size) == 2
    torch.manual_seed(0)
    x = torch.randn(size[0], size[1], device=DEVICE)
    # run triton kernel & pytorch equilalent
    z_triton = softmax(x)
    z_ref = torch.softmax(x, axis=1)
    # compare results
    torch.testing.assert_close(z_triton, z_ref, atol=atol, rtol=rtol)
    print("Test passed!")


# step 5
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["N"],  
        x_vals=[128*i for i in range(2,100)],  # argument values to use as an x-axis for the plot
        line_arg="provider",  # argument name whose value corresponds to a different line in the plot
        line_vals=["triton", "torch"],  # argument values corresponding to different lines
        line_names=["Triton", "Torch"],  # label names for the lines
        styles=[("green", "-"), ("blue", "-")],  # line styles for the lines
        ylabel="GB/s",
        plot_name="softmax-performance",  # name of the plot to use for saving; also used as a title for the plot
        args={'M': 4096}
    )
)
def benchmark(M, N,provider):
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)

    stream = getattr(torch,DEVICE.type).Stream()
    getattr(torch,DEVICE.type).set_stream(stream)

    if provider == "torch":
        ms = triton.testing.do_bench(lambda: torch.softmax(x, axis=-1))
    if provider == "triton":
        ms = triton.testing.do_bench(lambda: softmax(x))

    gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms)
if __name__ == "__main__":
    # always run unit-tests
    test_softmax_kernel(size=(1823, 781))
    import sys
    if (len(sys.argv) > 1 and sys.argv[1] == "--benchmark"):
        # run benchmarks
        benchmark.run(save_path=".", print_data=True)