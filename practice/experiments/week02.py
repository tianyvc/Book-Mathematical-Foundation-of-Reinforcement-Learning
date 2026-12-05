"""Week 2 experiment: implement run according to the weekly workbook."""
from ..run import run_week

def run(seed, steps, output):
    """Run the experiment and write results to the pathlib.Path output directory."""
    return run_week(2, seed, steps, output)
