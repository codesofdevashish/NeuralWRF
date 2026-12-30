"""Desktop application: probes the computer, tests it, and offers what it can run.

The server process never imports torch. Everything numerical happens in child processes, so a driver
crash or an out-of-memory kill takes down one job and not the application.
"""
