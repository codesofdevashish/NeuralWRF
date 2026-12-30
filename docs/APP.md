# How the program adapts to the computer

## The test

It runs once, when the program is first opened, and again whenever you ask. The program also notices when the processor, memory, graphics card, driver or PyTorch has changed and asks for a new test. Each device is tested in a separate process, so a crashing driver switches off that device and nothing else.

1. **Is it right?** A resting atmosphere must stay exactly at rest. A small storm is run in single precision and compared with a double-precision run on the processor. The device may differ by at most 20 times the error that the processor itself makes in single precision. Dry air and water must be conserved, and the learned scheme must run.
2. **How fast is it?** 3-D storms and 2-D slices are timed at several sizes, because a graphics card is often slower than the processor on small grids. On the processor, several thread counts are tried and the fastest is kept.
3. **How much memory does a cell need?** Measured, then given a 15% margin.

A device that fails step 1 is not used, however fast it is.

## The decisions

| Decision | Rule |
|---|---|
| Which device runs a grid | The fastest tested device on which it fits in the memory that is free *now* |
| Which grids can be chosen | Those that fit in memory and on disk; the others say what is missing |
| Suggested grid | The finest that finishes within 20 minutes |
| Processor memory | Free memory, less 1 GB or 15% of the total, whichever is more |
| Graphics memory | 88% of what is free |
| Time shown | Measured speed at that size, corrected by how long earlier runs really took |
| Learned turbulence | Only for cold outflows on 400 m and 200 m grids, the cases it was scored on |
| Training | Standard method above about 8.7 GB of free memory, low-memory method above about 3.8 GB, otherwise off |
| Double precision | Only on devices that support it; Apple graphics do not |

A run is checked against free memory again when you press Start. If it still runs out, the program says so and suggests a coarser grid.

## Runs

A run is a folder in `NeuralWRF/runs` in your home folder: configuration, NetCDF output, monitoring data, pictures and log. One calculation runs at a time. **Stop** saves the exact state, and **Continue** gives the same numbers as a run that was never stopped (tested bit for bit on the processor). The state is also saved every two minutes, so a crash or power cut loses little. Closing the window does not stop a run: open the program again to see it.

## Privacy and safety

The window is a page served by the program on this computer only (127.0.0.1). It needs a random key made at each start, and it refuses requests from other web pages. The program does not use the internet after installation and sends nothing anywhere.

## Limits of the evidence

- The test, planner, interface and installer have been run on Linux with a processor. Graphics cards, Windows and macOS were tested with simulated hardware only.
- 3-D storms have been run to the end on 4, 2 and 1 km grids. The 500 m and 250 m grids use the same scaling of the time step but have not been run to the end.
- Slider ranges were checked at their extremes on the coarser grids.
