"""Parallel execution helpers."""

import concurrent.futures
import traceback

from .logging_utils import log


def parallelize(func, args_list, executor_type="thread", max_workers=None):
    """
    Run func over args_list using ThreadPoolExecutor or ProcessPoolExecutor.

    Returns a list of tuples: (args, result, error).
    """
    Executor = (
        concurrent.futures.ThreadPoolExecutor
        if executor_type == "thread"
        else concurrent.futures.ProcessPoolExecutor
    )
    results = []
    print(f"Starting parallel execution with {max_workers} workers...")
    with Executor(max_workers=max_workers) as executor:
        future_to_args = {executor.submit(func, *args): args for args in args_list}

        for future in concurrent.futures.as_completed(future_to_args):
            args = future_to_args[future]
            try:
                result = future.result()
                log(f"✅ Success {args}: {result}")
                results.append((args, result, None))
            except KeyboardInterrupt:
                return results
            except Exception as e:
                error_msg = f"Error: {e}\n{traceback.format_exc()}"
                print(f"❌ Error {args}: {error_msg}")
                results.append((args, None, error_msg))

    return results
