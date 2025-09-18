import os
import glob
from pathlib import Path
import subprocess
import pandas as pd
import argparse

# 配置模型路径和参数（demo_dir 仍取脚本所在目录）
demo_dir = Path(__file__).parent

def main(args):
    input_dir = Path(args.input_dir) if args.input_dir else demo_dir
    output_dir = Path(args.output_dir) if args.output_dir else demo_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 遍历所有tif文件
    for tif_path in glob.glob(str(input_dir / '*.tif')):
        tif_file = Path(tif_path)
        fname = tif_file.name
        if fname.endswith('-C1.tif'):
            out_csv = output_dir / (fname.replace('-C1.tif', '-cells_C1.csv'))
            cmd = [
                'python',
                str(demo_dir / 'predict.py'),
                '-run', args.pnn_model,
                '-data', str(tif_file),
                '-r', args.pnn_score if args.pnn_score else '',
                '-d', args.device,
                '-b', str(args.batch_size),
                '-t', str(args.threshold),
                '-o', str(out_csv)
            ]
            # 清理空字符串参数（当 pnn_score 为空时）
            cmd = [c for c in cmd if c != '']
            print(f'Running PNN predict for {fname}...')
            subprocess.run(cmd, check=True)
            # 只保留x,y两列并小写
            df = pd.read_csv(out_csv)
            df2 = df[['X','Y']].copy()
            df2.columns = ['x','y']
            df2.to_csv(out_csv, index=False)
        elif fname.endswith('-C2.tif'):
            out_csv = output_dir / (fname.replace('-C2.tif', '-cells_C2.csv'))
            cmd = [
                'python',
                str(demo_dir / 'predict.py'),
                '-run', args.pv_model,
                '-data', str(tif_file),
                '-r', args.pv_score if args.pv_score else '',
                '-d', args.device,
                '-b', str(args.batch_size),
                '-t', str(args.threshold),
                '-o', str(out_csv)
            ]
            # 清理空字符串参数（当 pv_score 为空时）
            cmd = [c for c in cmd if c != '']
            print(f'Running PV predict for {fname}...')
            subprocess.run(cmd, check=True)
            # 只保留x,y两列并小写
            df = pd.read_csv(out_csv)
            df2 = df[['X','Y']].copy()
            df2.columns = ['x','y']
            df2.to_csv(out_csv, index=False)
        else:
            print(f'Skipping {fname}, not a C1 or C2 file.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch predict and keep only XY columns', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input_dir', type=str, default="/data/count_PNN/_ymz/20250918_AIRecognition/src/demoData", help='Directory containing input .tif files (defaults to current script directory)')
    parser.add_argument('--output_dir', type=str, default="/data/count_PNN/_ymz/20250918_AIRecognition/src/output/demoData_output", help='Directory to save output CSVs (defaults to current script directory)')
    parser.add_argument('--pnn_model', type=str, default='/data/count_PNN/_ymz/20250918_AIRecognition/src/checkpoint/pnn_v2_fasterrcnn_640/', help='PNN model run directory')
    parser.add_argument('--pnn_score', type=str, default='/data/count_PNN/_ymz/20250918_AIRecognition/src/checkpoint/pnn_v2_scoring_rank_learning/', help='PNN rescore run directory (set empty to disable)')
    parser.add_argument('--pv_model', type=str, default='/data/count_PNN/_ymz/20250918_AIRecognition/src/checkpoint/pv_v2_fasterrcnn_640/', help='PV model run directory')
    parser.add_argument('--pv_score', type=str, default='/data/count_PNN/_ymz/20250918_AIRecognition/src/checkpoint/pv_v2_scoring_rank_learning/', help='PV rescore run directory (set empty to disable)')
    parser.add_argument('--device', type=str, default='cuda:0', help="Device to use; e.g., 'cpu', 'cuda:0'")
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for predict.py')
    parser.add_argument('--threshold', type=float, default=0.0, help='Detection threshold for predict.py')
    args = parser.parse_args()
    main(args)