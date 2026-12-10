#include "msa.h"
// Dispatcher for OpenBPU4 MiniMax MSA (mode=0) on up to 4 cores.
// Each active hart runs its jobs inside one CTA. IDX can submit the next job
// while the current job consumes its published IDs.
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start
.equ row_word, 0x0800f800
.equ desc_smem, 0x0800ff80
.equ ddr, 0x100000000

.macro lane reg
    .insn r 0x33, 0, 0x60, \reg, zero, zero
.endm
.macro init slot, count
    li t0, \slot
    li t1, \count
    .insn r 0x5b, 0, 1, t6, t0, t1
    bnez t6, .Lreject
.endm
.macro phase slot, parity
    .insn r 0x5b, 4, 1, t6, \slot, \parity
    addi t6, t6, -1
    bnez t6, .Lreject
.endm
.macro fence_smem
    .insn r 0x5b, 6, 1, t6, zero, zero
    bnez t6, .Lreject
.endm
.macro fence_gmem
    .insn r 0x5b, 7, 1, t6, zero, zero
    bnez t6, .Lreject
.endm
.macro save_job reg
    li t0, row_word
    li t1, 1
    csrw 0x00a, t1
    sw \reg, 0(t0)
    li t1, 255
    csrw 0x00a, t1
.endm
.macro pool_addr dst
    li \dst, (ddr + MSA_KV_BASE)
#if DISTINCT_KV
    csrr t0, mhartid
    li t1, MSA_POOL_STRIDE
    mul t0, t0, t1
    add \dst, \dst, t0
#endif
.endm

_start:
    csrr s11, mhartid
#if JOBS < CORES
    li t0, JOBS
    bltu s11, t0, .Lactive
    .word 0x00c0007b
    .word 0x00e0007b
    j done
.Lactive:
#endif
#if USE_IDX
    .word 0x00c0007b
    init 14, 1
    init 15, 1
    mv a0, s11
    call .Lsubmit
.Lidx_job:
    srli s0, s11, CORE_LOG
    andi s1, s0, 1
    addi t0, s1, 14
    srli t1, s0, 1
    andi t1, t1, 1
    phase t0, t1
.globl msa_published
msa_published:
#if !SERIAL_PIPE
    addi s2, s11, CORES
    li t0, JOBS
    bgeu s2, t0, .Ltail
    mv a0, s2
    call .Lsubmit
.Ltail:
#endif
    // SUBMIT has retired after snapshotting desc_smem. Export uses dest=i&1.
    save_job s11
    slli s1, s1, 11
    li a0, 0x0800e000
    add a0, a0, s1
#else
#if BLOCKS > 0
    li t0, 2
    .word 0x00c2807b
    csrr s10, 0x00e
    bnez s10, .Lmsa_helper
    init 8, 1
#else
    .word 0x00c0007b
#endif
.Lnative_job:
.globl msa_native
msa_native:
    save_job s11
    fence_smem
    slli t0, s11, 7
    li a0, (ddr + MSA_DESC_BASE)
    add a0, a0, t0
    li a1, BLOCKS
    lane a2
    li a3, ROWS
    call msa_producer
.globl msa_producer_done
msa_producer_done:
    li a0, 0x0800e000
#endif
.globl msa_export
msa_export:
    // Each 128 B packet contains two 64 B ID rows. Export the padding half of
    // the final packet for odd ROWS so the host can check every published byte.
    li t0, row_word
    lw s11, 0(t0)
    lane t0
    slli t0, t0, 3
    add t1, a0, t0
    slli t2, s11, 11
    add t2, t2, t0
    li t0, (ddr + MSA_IDS_OUT)
    add t2, t2, t0
    .rept ((ROWS + 1) & ~1)
    ld t3, 0(t1)
    sd t3, 0(t2)
    addi t1, t1, 64
    addi t2, t2, 64
    .endr
.globl msa_export_done
msa_export_done:
#if FULL
    // a0 already holds id_smem_ptr (0x0800e000 or 0x0800e800).
    mv a1, s11
    lane a2
    li a3, ddr
    slli t0, s11, 7
    add t0, a3, t0
    lwu a4, (MSA_DESC_BASE + 4)(t0)
    pool_addr a5
    call msa_attention
    bnez a0, .Lreject
#endif
    li t0, row_word
    lw s11, 0(t0)
.globl msa_row_done
msa_row_done:
    addi s11, s11, CORES
    li t0, JOBS
    bgeu s11, t0, .Lfinish
#if USE_IDX
#if SERIAL_PIPE
    mv a0, s11
    call .Lsubmit
#endif
    j .Lidx_job
#else
    j .Lnative_job
#endif
.Lfinish:
    fence_gmem
    .word 0x00e0007b
    j done

#if USE_IDX
.Lsubmit:
    lane t0
    slli t0, t0, 3
    li t1, (ddr + MSA_DESC_BASE)
    add t1, t1, t0
    slli t2, a0, 7
    add t1, t1, t2
    li t3, desc_smem
    add t0, t0, t3
    ld t4, 0(t1)
    ld t5, 64(t1)
    sd t4, 0(t0)
    sd t5, 64(t0)
    srli t1, a0, CORE_LOG
    andi t2, t1, 1
    addi t4, t2, 14
    andi t1, t1, 3
    slli t1, t1, 4
    or t4, t4, t1
    fence_smem
.globl msa_submit
msa_submit:
    .insn r 0x5b, 0, 3, t6, t3, t4
    bnez t6, .Lreject
    ret
#else
#if BLOCKS > 0
.Lmsa_helper:
    li a1, BLOCKS
    lane a2
    li a3, ROWS
    j msa_reducer
#endif
#endif
.Lreject:
    .word 0
.section .text.done,"ax",@progbits
.globl done
done:
    j done
