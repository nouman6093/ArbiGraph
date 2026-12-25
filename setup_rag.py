"""Download HotpotQA training data and clone the official HotpotQA scorer."""

import argparse
import json
import os
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = Path(
    os.environ.get(
        'ARBIGRAPH_HOTPOTQA_PATH',
        REPO_ROOT / 'source' / 'tasks' / 'rag_task' / 'hotpot_train_v1.1.json',
    )
)
DEFAULT_SCORER_DIR = REPO_ROOT.parent / 'hotpotqa'
HOTPOT_SCORER_REPO = 'https://github.com/hotpotqa/hotpot.git'


def download_hotpotqa(output_path: Path) -> None:
    if output_path.exists():
        print(f'HotpotQA dataset already exists at {output_path}')
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading HotpotQA distractor train split to {output_path}...')
    from datasets import load_dataset

    ds = load_dataset('hotpotqa/hotpot_qa', 'distractor', split='train')
    records = [
        {
            '_id': row['id'],
            'question': row['question'],
            'answer': row['answer'],
            'type': row['type'],
            'level': row['level'],
            'supporting_facts': [
                [t, s]
                for t, s in zip(row['supporting_facts']['title'], row['supporting_facts']['sent_id'])
            ],
            'context': [
                [t, s]
                for t, s in zip(row['context']['title'], row['context']['sentences'])
            ],
        }
        for row in ds
    ]
    tmp_path = output_path.with_suffix('.tmp')
    with tmp_path.open('w', encoding='utf-8') as handle:
        json.dump(records, handle)
    tmp_path.replace(output_path)
    print(f'Saved {len(records)} HotpotQA rows to {output_path}')


def clone_scorer(scorer_dir: Path) -> None:
    if (scorer_dir / 'hotpot_evaluate_v1.py').exists():
        print(f'HotpotQA scorer already exists at {scorer_dir}')
        return
    print(f'Cloning HotpotQA scorer to {scorer_dir}...')
    subprocess.run(['git', 'clone', HOTPOT_SCORER_REPO, str(scorer_dir)], check=True)
    print(f'Cloned HotpotQA scorer to {scorer_dir}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Set up HotpotQA data and official scorer for ArbiGraph RAG tasks.')
    parser.add_argument('--data-path', type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument('--scorer-dir', type=Path, default=DEFAULT_SCORER_DIR)
    args = parser.parse_args()
    download_hotpotqa(args.data_path)
    clone_scorer(args.scorer_dir)
    print('RAG setup complete.')


if __name__ == '__main__':
    main()
