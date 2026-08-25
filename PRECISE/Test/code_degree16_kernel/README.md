# High-Degree Activation Kernels

This directory contains the PRECISE four-opening masked implementations of:

- degree-16 GELU with a 13-bit interval guard;
- degree-17 Sigmoid with a 13-bit interval guard; and
- degree-17 Tanh with a 13-bit interval guard.

Each polynomial kernel opens four masked differences and therefore uses `8l` online bits in four rounds for an `l`-bit ring. This kernel cost excludes the interval guard and branch selections. Dealer material is generated through the SHAFT trusted-first-party provider path and is excluded from online communication.

Run the joint 2PC validation from the repository root:

```bash
python PRECISE/Test/code_degree16_kernel/validate_both.py
```

The validation compares each masked kernel against its bit-exact fixed-point formula and records communication and round counts for both the kernel and complete activation.
