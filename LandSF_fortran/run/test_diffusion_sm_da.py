import sys
import time
import argparse
import xarray as xr
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description='Test Python Diffusion DA Script (sleep 20s)')
    parser.add_argument('--input', type=str, required=True, help='Input file path from Fortran')
    parser.add_argument('--output', type=str, required=True, help='Output file path to Fortran')
    args = parser.parse_args()
    return args

def main():
    config = parse_args()

    print("="*50)
    print("[Python Test Script] Start running (will sleep 20s)...")
    print(f"[Python Test Script] Input file path: {config.input}")
    print(f"[Python Test Script] Output file path: {config.output}")
    print(f"[Python Test Script] Sleep start at: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    time.sleep(20)

    ds_out = xr.Dataset(
        attrs={
            'script_name': 'test_diffusion_sm_da.py',
            'sleep_time_s': 20,
            'create_time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'status': 'success'
        }
    )
    ds_out.to_netcdf(config.output)
    print(f"[Python Test Script] Sleep end at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[Python Test Script] Output NetCDF file created: {config.output}")
    print("="*50)

    sys.exit(0)

if __name__ == "__main__":
    main()