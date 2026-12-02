import os
import sys
import argparse
import warnings
sys.dont_write_bytecode = True
warnings.simplefilter(action='ignore', category=FutureWarning)

import pandas as pd
from scipy import stats

from helpers.pipeline import Pipeline

"""
Lite script: PHQ-8 (depression) scores by pain group for the analysed sample, without running the full AL pipeline.

The PHQ-8 was only administered in one task version (the file with a PHQ8 column, v1b). The pipeline drops columns
that are not in the first data file when it combines the files, so the PHQ-8 scores are read directly from the file(s)
that contain them and matched to the participants kept after the pipeline's exclusions (same steps as Pipeline.run).

Prints, for each pain group:
    n with PHQ-8, that n as % of the group's full analysed sample (all task versions), PHQ-8 mean (SD),
    and n (%) at or above the depression cutoff (PHQ-8 >= 10, as in the pipeline's depression_cutoff)
plus a one-way ANOVA across the groups.

Run from the repository root (same as AL_main.py):
    python AL/lite_phq8_summary.py

Outputs:
    AL/stats/phq8_summary.csv        - the table
    AL/stats/phq8_participants.csv   - per-participant PHQ-8 scores used
"""

#Same settings as AL_main.py
KWARGS = {'file_path':                      r'AL/data',
          'file_name':                      [r'v1a_avoid_pain.csv', r'v1b_avoid_paindepression.csv'],
          'accuracy_exclusion_threshold':   70,
          'RT_low_threshold':               200,
          'RT_high_threshold':              5000}

DEPRESSION_CUTOFF = 10


def main(kwargs: dict) -> None:

    pipeline = Pipeline()
    pipeline.set_parameters(**kwargs)
    g = pipeline.group_code

    #Load and process the data (same steps as Pipeline.run), to get the analysed participants
    pipeline.load_data(file_path=pipeline.file_path, file_name=pipeline.file_name)
    pipeline.exclude_pain(threshold=pipeline.pain_cutoff)
    pipeline.process_data()
    kept = pipeline.data.groupby('participant_id')[[g, 'task']].first()

    #PHQ-8 scores, read from the file(s) that contain them
    phq = []
    for file_name in pipeline.file_name:
        file_data = pd.read_csv(os.path.join(pipeline.file_path, file_name))
        if 'PHQ8' in file_data.columns:
            print(f'PHQ-8 scores found in {file_name}')
            phq.append(file_data.groupby('participant_id')['PHQ8'].first())
    if len(phq) == 0:
        raise ValueError('No data file contains a PHQ8 column.')
    phq = pd.concat(phq)
    phq = phq[~phq.index.duplicated()]

    data = kept.join(phq, how='left')
    data.reset_index().to_csv('AL/stats/phq8_participants.csv', index=False)
    with_phq = data.dropna(subset=['PHQ8'])
    print(f'Analysed participants: {len(data)}; with PHQ-8: {len(with_phq)}')
    print('Analysed participants per task version: ' + ', '.join(f'{k} = {v}' for k, v in data.groupby('task').size().items()))

    #Summary table
    rows = []
    for group in pipeline.group_labels + ['total']:
        group_all = data if group == 'total' else data[data[g] == group]
        scores = group_all['PHQ8'].dropna().astype(float)
        above = (scores >= DEPRESSION_CUTOFF).sum()
        rows.append({'group': group,
                     'n_PHQ8': len(scores),
                     'n_group_total': len(group_all),
                     'pct_of_group_total': 100 * len(scores) / len(group_all),
                     'mean': scores.mean(),
                     'sd': scores.std(),
                     f'n_PHQ8_ge_{DEPRESSION_CUTOFF}': above,
                     f'pct_PHQ8_ge_{DEPRESSION_CUTOFF}': 100 * above / len(scores) if len(scores) > 0 else float('nan')})
    summary = pd.DataFrame(rows)
    summary.to_csv('AL/stats/phq8_summary.csv', index=False)

    display = pd.DataFrame({'Group': summary['group'].str.title(),
                            'n (PHQ-8)': summary['n_PHQ8'],
                            '% of group total': [f'{p:.1f}% (of {n})' for p, n in zip(summary['pct_of_group_total'], summary['n_group_total'])],
                            'PHQ-8 M (SD)': [f'{m:.2f} ({s:.2f})' for m, s in zip(summary['mean'], summary['sd'])],
                            f'PHQ-8 >= {DEPRESSION_CUTOFF}': [f'{n} ({p:.1f}%)' for n, p in zip(summary[f'n_PHQ8_ge_{DEPRESSION_CUTOFF}'], summary[f'pct_PHQ8_ge_{DEPRESSION_CUTOFF}'])]})
    pd.set_option('display.width', 200)
    print('\nPHQ-8 by pain group (analysed sample)')
    print(display.to_string(index=False))

    #One-way ANOVA across groups
    groups = [with_phq.loc[with_phq[g] == group, 'PHQ8'].astype(float) for group in pipeline.group_labels]
    F, p = stats.f_oneway(*groups)
    p_text = '< .0001' if p < .0001 else f'= {p:.4f}'.replace('0.', '.', 1)
    print(f'\nOne-way ANOVA: F({len(groups) - 1}, {len(with_phq) - len(groups)}) = {F:.2f}, p {p_text}')
    print('\nSaved AL/stats/phq8_summary.csv and AL/stats/phq8_participants.csv')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='PHQ-8 scores by pain group for the analysed sample.')
    parser.add_argument('--file_path', default=KWARGS['file_path'], help='Folder with the raw data files (default: as in AL_main.py)')
    parser.add_argument('--file_names', nargs='+', default=KWARGS['file_name'], help='Raw data file names (default: as in AL_main.py)')
    args = parser.parse_args()

    main({**KWARGS, 'file_path': args.file_path, 'file_name': args.file_names})
