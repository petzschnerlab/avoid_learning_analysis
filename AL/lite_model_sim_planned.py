import os
import sys
import argparse
import warnings
sys.dont_write_bytecode = True
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
import pandas as pd

from helpers.pipeline import Pipeline

"""
Lite script: planned group comparisons (no pain vs chronic pain, no pain vs acute pain) on the SIMULATED behaviour
of the best model (Advantage) and the runner-up model (Relative), without running the full AL pipeline:
    Advantage: learning accuracy (Table S8) and transfer choice rate (Table S9)
    Relative:  learning accuracy (Table S14)

Same data and tests as ReportFunctions.load_modelling_results:
    data: AL/modelling/modelsimulation_accuracy_data.csv and modelsimulation_choice_data.csv, filtered to the best model;
          each simulated run is one 'participant'
    test: Statistics.planned_ttests (independent t-test; Welch's correction when variances differ, as everywhere else)
These are planned comparisons, not the Tukey post-hoc tests.

Consistency check: before computing the new comparisons, the script re-runs the comparisons that are currently in the
two tables on the same files, and reads the saved GLMM results files if they exist, then compares everything against
the values in the tables. If all rows match, the files you have are the ones the tables were made from.

Run from the repository root (same as AL_main.py):
    python AL/lite_model_sim_planned.py                 #Advantage, Relative, and Hybrid models
    python AL/lite_model_sim_planned.py --models Advantage+novel Relative+novel

Outputs (one set per model):
    AL/modelling/model_behaviours_<model>_learning_accuracy_planned_group.csv
    AL/modelling/model_behaviours_<model>_transfer_choice_rate_planned_group.csv
"""

#Same settings as AL_main.py
KWARGS = {'file_path': r'AL/data',
          'file_name': [r'v1a_avoid_pain.csv', r'v1b_avoid_paindepression.csv']}

NEW_COMPARISONS = [['no pain', 'chronic pain'], ['no pain', 'acute pain']]
OLD_COMPARISONS = [['chronic pain', 'no pain'], ['chronic pain', 'acute pain']]

#Values currently in the simulated learning accuracy table (df, test value, p), used for the consistency check
LEARNING_PLANNED = {
    'chronic pain vs no pain':                             (184, -0.57, .5716),
    'chronic pain vs acute pain':                          (129, 0.89, .3760),
    'chronic pain~Reward vs no pain~Reward':               (184, -0.47, .6411),
    'chronic pain~Punish vs no pain~Punish':               (184, -0.51, .6106),
    'chronic pain~Reward-Punish vs no pain~Reward-Punish': (184, 0.06, .9547),
}
LEARNING_GLMM = {
    'Group':              (2, 2.76, .2517),
    'Context':            (1, 0.01, .9273),
    'Time':               (3, 816.70, 0.0),   #0.0 = reported as <.0001
    'Group:Context':      (2, 2.73, .2552),
    'Group:Time':         (6, 3.24, .7781),
    'Context:Time':       (3, 5.84, .1196),
    'Group:Context:Time': (6, 16.17, .0128),
}
LEARNING_TERMS = {'group_code': 'Group', 'symbol_name': 'Context', 'binned_trial': 'Time',
                  'group_code:symbol_name': 'Group:Context', 'group_code:binned_trial': 'Group:Time',
                  'symbol_name:binned_trial': 'Context:Time', 'group_code:symbol_name:binned_trial': 'Group:Context:Time'}

#Values currently in the simulated transfer choice rate table
TRANSFER_PLANNED = {
    'chronic pain vs no pain':    (184, 0.75, .4570),
    'chronic pain vs acute pain': (129, 2.82, .0055),
    'High Reward vs Low Punish':  (238, 29.03, 0.0),
    'Low Reward vs Low Punish':   (238, 0.76, .4491),
    'no pain~High Reward-Low Punish vs acute pain~High Reward-Low Punish':     (159, -2.47, .0145),
    'no pain~High Reward-Low Punish vs chronic pain~High Reward-Low Punish':   (184, -3.46, .0007),
    'acute pain~High Reward-Low Punish vs chronic pain~High Reward-Low Punish': (129, -0.55, .5799),
    'no pain~Low Reward-Low Punish vs acute pain~Low Reward-Low Punish':       (159, 1.25, .2141),
    'no pain~Low Reward-Low Punish vs chronic pain~Low Reward-Low Punish':     (184, 3.04, .0027),
    'acute pain~Low Reward-Low Punish vs chronic pain~Low Reward-Low Punish':  (129, 1.48, .1406),
}
TRANSFER_GLMM = {
    'Group':               (2, 1.28, .5272),
    'Stimulus Type':       (4, 791.45, 0.0),
    'Group:Stimulus Type': (8, 39.41, 0.0),
}
TRANSFER_TERMS = {'group_code': 'Group', 'symbol': 'Stimulus Type', 'group_code:symbol': 'Group:Stimulus Type'}

#Values currently in the Relative model's simulated learning accuracy table (Table S14)
RELATIVE_LEARNING_PLANNED = {
    'chronic pain vs no pain':                             (184, -0.87, .3860),
    'chronic pain vs acute pain':                          (129, 0.85, .3956),
    'chronic pain~Reward vs no pain~Reward':               (145, -1.51, .1341),
    'chronic pain~Punish vs no pain~Punish':               (184, 0.11, .9119),
    'chronic pain~Reward-Punish vs no pain~Reward-Punish': (135, -1.64, .1040),
}
RELATIVE_LEARNING_GLMM = {
    'Group':              (2, 2.76, .2516),
    'Context':            (1, 0.01, .9203),
    'Time':               (3, 816.70, 0.0),
    'Group:Context':      (2, 2.73, .2554),
    'Group:Time':         (6, 3.24, .7782),
    'Context:Time':       (3, 5.84, .1200),
    'Group:Context:Time': (6, 16.17, .0130),
}

#Table values per model (matched on the model name); None = no table to check yet
EXPECTED = {'advantage': {'learning_planned': LEARNING_PLANNED, 'learning_glmm': LEARNING_GLMM,
                          'transfer_planned': TRANSFER_PLANNED, 'transfer_glmm': TRANSFER_GLMM},
            'relative':  {'learning_planned': RELATIVE_LEARNING_PLANNED, 'learning_glmm': RELATIVE_LEARNING_GLMM,
                          'transfer_planned': None, 'transfer_glmm': None}}


#Name fragments that identify each mixture model (the Relative model is called ContextualQ in the modelling code)
MODEL_KEYS = {'advantage': ['advantage'], 'relative': ['relative', 'contextualq'], 'hybrid': ['hybrid']}


def get_mixture_models() -> list:

    """The Advantage, Relative, and Hybrid models present in the simulation file"""

    simulated = list(pd.read_csv('AL/modelling/modelsimulation_accuracy_data.csv', usecols=['model'])['model'].unique())
    print('Models in modelsimulation_accuracy_data.csv: ' + ', '.join(simulated))
    selected = []
    for key in ['advantage', 'relative', 'hybrid']:
        found = [m for m in simulated if any(k in m.lower() for k in MODEL_KEYS[key])]
        if len(found) == 0:
            print(f'WARNING: no {key.title()} model found in the simulation file.')
        selected.extend(found)
    return selected


def expected_for(model: str) -> dict:

    """Table values for this model, matched on its name (Advantage or Relative), or None"""

    for key, tables in EXPECTED.items():
        if any(k in model.lower() for k in MODEL_KEYS[key]):
            return tables
    return None


def load_simulations(best_model: str, g: str) -> tuple:

    """Load the simulated learning and transfer data exactly as load_modelling_results does"""

    accuracy = pd.read_csv('AL/modelling/modelsimulation_accuracy_data.csv')
    accuracy = accuracy.rename(columns={'context': 'symbol_name', 'run': 'participant_id', 'group': g})
    accuracy['symbol_name'] = accuracy['symbol_name'].replace({'Loss Avoid': 'Punish'})
    accuracy = accuracy[accuracy['model'] == best_model]

    choice = pd.read_csv('AL/modelling/modelsimulation_choice_data.csv')
    choice = choice.rename(columns={'group': g})
    choice = choice[choice['model'] == best_model].copy()
    choice['participant_id'] = np.arange(1, len(choice) + 1)
    choice = choice.melt(id_vars=[g, 'participant_id'], value_vars=['A', 'B', 'E', 'F', 'N'], var_name='symbol', value_name='choice_rate')
    choice['symbol'] = choice['symbol'].replace({'A': 'High Reward', 'B': 'Low Reward', 'E': 'Low Punish', 'F': 'High Punish', 'N': 'Novel'})
    choice = choice.set_index([g, 'participant_id', 'symbol']).sort_index().reset_index()

    #Simulated runs must have unique ids across groups, or planned_ttests would treat group comparisons as paired
    runs_per_id = accuracy.groupby('participant_id')[g].nunique()
    if (runs_per_id > 1).any():
        warnings.warn(f'{int((runs_per_id > 1).sum())} learning run id(s) appear in more than one group; group comparisons may be run as paired t-tests.')

    return accuracy, choice


def format_p(p: float) -> str:
    return '<.0001' if p < .0001 else f'{p:.4f}'.replace('0.', '.', 1)


def matches(df: float, value: float, p: float, expected: tuple) -> bool:

    """Same df (rounded), test value (2 decimals) and p (4 decimals, or both <.0001) as the table.
    p may differ by 1 in the 4th decimal (rounding of values right at the boundary, e.g. .92735)"""

    exp_df, exp_value, exp_p = expected
    p_match = (p < .0001 and exp_p < .0001) or abs(round(p, 4) - exp_p) < 1.01e-4
    return int(round(df)) == exp_df and abs(round(value, 2) - exp_value) < 1e-9 and p_match


def compare_planned(results: pd.DataFrame, expected: dict) -> list:

    rows = []
    for _, row in results.iterrows():
        exp = expected[row['comparison']]
        rows.append({'effect': row['comparison'], 'df': row['df'], 'value': row['t_value'], 'p': row['p_value'],
                     'table': exp, 'match': matches(row['df'], row['t_value'], row['p_value'], exp)})
    return rows


def check_learning_planned(pipeline: Pipeline, accuracy: pd.DataFrame, g: str, expected: dict) -> list:

    """Re-run the comparisons currently in the simulated learning table"""

    data = pipeline.average_byfactor(accuracy, 'accuracy', g)
    group = pipeline.planned_ttests('accuracy', g, OLD_COMPARISONS, data)['model_summary']

    factors = [g, 'symbol_name']
    data1 = pipeline.average_byfactor(accuracy, 'accuracy', factors)
    data2 = pipeline.manipulate_data(data1, 'accuracy', 'symbol_name', 'Reward-Punish')
    comparisons = [['chronic pain~Reward', 'no pain~Reward'],
                   ['chronic pain~Punish', 'no pain~Punish'],
                   ['chronic pain~Reward-Punish', 'no pain~Reward-Punish']]
    interaction = pipeline.planned_ttests('accuracy', factors, comparisons, [data1, data1, data2])['model_summary']

    return compare_planned(pd.concat([group, interaction]), expected)


def check_transfer_planned(pipeline: Pipeline, choice: pd.DataFrame, g: str, expected: dict) -> list:

    """Re-run the comparisons currently in the simulated transfer table"""

    data = pipeline.average_byfactor(choice, 'choice_rate', g)
    group = pipeline.planned_ttests('choice_rate', g, OLD_COMPARISONS, data)['model_summary']

    context = pipeline.planned_ttests('choice_rate', 'symbol', [['High Reward', 'Low Punish'], ['Low Reward', 'Low Punish']], choice)['model_summary']

    comparisons = [['no pain~High Reward-Low Punish', 'acute pain~High Reward-Low Punish'],
                   ['no pain~High Reward-Low Punish', 'chronic pain~High Reward-Low Punish'],
                   ['acute pain~High Reward-Low Punish', 'chronic pain~High Reward-Low Punish'],
                   ['no pain~Low Reward-Low Punish', 'acute pain~Low Reward-Low Punish'],
                   ['no pain~Low Reward-Low Punish', 'chronic pain~Low Reward-Low Punish'],
                   ['acute pain~Low Reward-Low Punish', 'chronic pain~Low Reward-Low Punish']]
    data = pipeline.average_byfactor(choice, 'choice_rate', [g, 'symbol'])
    data1 = pipeline.manipulate_data(data, 'choice_rate', 'symbol', 'High Reward-Low Punish')
    data2 = pipeline.manipulate_data(data, 'choice_rate', 'symbol', 'Low Reward-Low Punish')
    interaction = pipeline.planned_ttests('choice_rate', [g, 'symbol'], comparisons, [data1, data1, data1, data2, data2, data2])['model_summary']

    return compare_planned(pd.concat([group, context, interaction]), expected)


def check_glmm(path: str, terms: dict, expected: dict) -> list:

    """Read a saved simulated-data GLMM results file (if present) and compare it with the table"""

    if not os.path.exists(path):
        print(f'\n(GLMM results file not found, skipping this GLMM check: {path})')
        return []

    results = pd.read_csv(path, index_col=0)
    #afex LRT tables use 'Chi Df'/'Chisq'/'Pr(>Chisq)'; car::Anova Wald tables use 'Df'/'Chisq'/'Pr(>Chisq)'
    df_column = 'Chi Df' if 'Chi Df' in results.columns else 'Df'
    rows = []
    for term, label in terms.items():
        if term not in results.index:
            rows.append({'effect': label, 'df': np.nan, 'value': np.nan, 'p': np.nan, 'table': expected[label], 'match': False})
            continue
        df, value, p = results.loc[term, df_column], results.loc[term, 'Chisq'], results.loc[term, 'Pr(>Chisq)']
        rows.append({'effect': label, 'df': df, 'value': value, 'p': p, 'table': expected[label],
                     'match': matches(df, value, p, expected[label])})
    print(f'\n(GLMM results read from {path})')
    return rows


def print_check(rows: list, title: str) -> bool:

    if len(rows) == 0:
        return True
    table = pd.DataFrame([{'effect': r['effect'],
                           'df': f"{r['df']:.0f}" if pd.notna(r['df']) else 'missing',
                           'value': f"{r['value']:.2f}" if pd.notna(r['value']) else '',
                           'p': format_p(r['p']) if pd.notna(r['p']) else '',
                           'table': f"{r['table'][0]}, {r['table'][1]:.2f}, {format_p(r['table'][2])}",
                           'check': 'OK' if r['match'] else 'MISMATCH'} for r in rows])
    print(f'\n{title}')
    print(table.to_string(index=False))
    return all(r['match'] for r in rows)


def print_new(results: pd.DataFrame, title: str, data: pd.DataFrame, g: str) -> None:

    display = results[['comparison', 'df', 't_value', 'p_value', 'cohens_d', 'homogeneity_assumption']].copy()
    display['df'] = display['df'].round(2)
    display['t_value'] = display['t_value'].round(2)
    display['p_value'] = display['p_value'].apply(format_p)
    display['cohens_d'] = display['cohens_d'].round(2)
    print(f'\n{title}')
    print(display.to_string(index=False))
    print('n (simulated runs): ' + ', '.join(f'{k} = {v}' for k, v in data.groupby(g)['participant_id'].nunique().items()))


def run_model(pipeline: Pipeline, model: str) -> None:

    g = pipeline.group_code
    gid = pipeline.split_by_group_id
    print(f'\n{"=" * 100}\nModel: {model}\n{"=" * 100}')
    accuracy, choice = load_simulations(model, g)

    #Consistency checks against the current tables
    expected = expected_for(model)
    if expected is None:
        print('(No table values stored for this model; skipping the consistency checks.)')
    else:
        checks = [print_check(check_learning_planned(pipeline, accuracy, g, expected['learning_planned']),
                              'CHECK, learning accuracy: current planned comparisons re-run on these files')]
        #The pipeline saves the simulated GLMMs under one name for whichever model it last ran (the best model)
        checks.append(print_check(check_glmm(f'AL/modelling/model_behaviours_{gid}_stats_learning_data_trials_accuracy_results.csv',
                                             LEARNING_TERMS, expected['learning_glmm']),
                                  'CHECK, learning accuracy: saved GLMM results vs table (file is from the last model the pipeline ran)'))
        if expected['transfer_planned'] is not None:
            checks.append(print_check(check_transfer_planned(pipeline, choice, g, expected['transfer_planned']),
                                      'CHECK, transfer choice rate: current planned comparisons re-run on these files'))
        if expected['transfer_glmm'] is not None:
            checks.append(print_check(check_glmm(f'AL/modelling/model_behaviours_{gid}_stats_transfer_data_choice_rate_results.csv',
                                                 TRANSFER_TERMS, expected['transfer_glmm']),
                                      'CHECK, transfer choice rate: saved GLMM results vs table (file is from the last model the pipeline ran)'))
        if all(checks):
            print('\nAll checked rows match the table(s): these are the files the table(s) were made from.')
        else:
            print('\nWARNING: some rows do not match the table(s). These may not be the files the table(s) were made from '
                  '(e.g. a different simulation run or model); check before using the new comparisons.')

    #New planned group comparisons
    name = model.replace('+', '_')
    data = pipeline.average_byfactor(accuracy, 'accuracy', g)
    results = pipeline.planned_ttests('accuracy', g, NEW_COMPARISONS, data)['model_summary']
    results.to_csv(f'AL/modelling/model_behaviours_{name}_learning_accuracy_planned_group.csv', index=False)
    print_new(results, f'NEW ({model}): simulated learning accuracy, planned group comparisons', data, g)

    data = pipeline.average_byfactor(choice, 'choice_rate', g)
    results = pipeline.planned_ttests('choice_rate', g, NEW_COMPARISONS, data)['model_summary']
    results.to_csv(f'AL/modelling/model_behaviours_{name}_transfer_choice_rate_planned_group.csv', index=False)
    print_new(results, f'NEW ({model}): simulated transfer choice rate, planned group comparisons', data, g)


def main(models: list = None) -> None:

    pipeline = Pipeline()
    pipeline.set_parameters(**KWARGS)
    models = models if models else get_mixture_models()
    pd.set_option('display.width', 220)
    for model in models:
        run_model(pipeline, model)
    print('\nSaved the new comparisons to AL/modelling/model_behaviours_<model>_*_planned_group.csv')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Planned group comparisons on the simulated behaviour, with a consistency check against the tables.')
    parser.add_argument('--models', nargs='+', default=None, help='Models to run, e.g. Advantage+novel Relative+novel (default: the Advantage, Relative, and Hybrid models in the simulation file)')
    args = parser.parse_args()

    main(args.models)
