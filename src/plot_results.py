"""Render portfolio figures from the saved, reproduced aggregate results.

Run from the repository root: python src/plot_results.py
This script formats existing results; it does not fit or tune models.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
MODEL_ORDER = ['Elastic Net', 'Random Forest', 'KNN']
BLUE = '#28658B'
TEAL = '#21877F'
ORANGE = '#CB783B'
INK = '#263746'


def format_axes(axis):
    axis.set_axisbelow(True)
    axis.grid(axis='y', color='#E4E9ED', linewidth=0.8)
    axis.spines[['top', 'right']].set_visible(False)
    axis.spines[['left', 'bottom']].set_color('#C7D0D7')
    axis.tick_params(colors=INK, length=0, pad=8)
    axis.set_ylim(bottom=0)


def label_bars(axis, positions, values, color):
    bars = axis.bar(positions, values, width=0.34, color=color, zorder=3)
    axis.bar_label(bars, labels=[f'{value:,.1f}' for value in values], padding=4, fontsize=9)
    return bars


def baseline_comparison():
    results = pd.read_csv(RESULTS / 'forecasting' / 'baseline_model_metrics.csv')
    naive = results.loc[results.model.str.startswith('Naive'), 'test_rmse_mwh'].iloc[0] / 1000
    models = results.loc[~results.model.str.startswith('Naive')].copy()
    models['model'] = models.model.replace({'Random forest': 'Random Forest'})
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True, layout='constrained')
    x = np.arange(len(MODEL_ORDER))
    for axis, metric, title in zip(axes, ['cv_rmse_mwh', 'test_rmse_mwh'],
                                   ['2024 expanding validation', '2025 holdout']):
        table = models.pivot(index='model', columns='lag', values=metric).loc[MODEL_ORDER] / 1000
        label_bars(axis, x - .18, table.LY, BLUE)
        label_bars(axis, x + .18, table.LM, ORANGE)
        axis.set(title=title, xticks=x, xticklabels=MODEL_ORDER)
        format_axes(axis)
        axis.set_ylim(0, 380)
    axes[0].set_ylabel('RMSE (thousand MWh)')
    axes[1].axhline(naive, color='#5D6870', linewidth=1.4, linestyle='--', zorder=2,
                    label=f'Seasonal naive: {naive:.1f}')
    axes[1].legend(loc='upper left', frameon=False, fontsize=9)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                            plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
                   labels=['Prior-year features (LY)', 'Prior-month features (LM)'],
                   loc='upper left', frameon=False, fontsize=9)
    figure.savefig(FIGURES / 'baseline_forecast_comparison.png', dpi=200, facecolor='white')
    plt.close(figure)


def data_center_comparison():
    results = pd.read_csv(RESULTS / 'forecasting' / 'data_center_model_metrics.csv')
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True, layout='constrained')
    x = np.arange(len(MODEL_ORDER))
    for axis, metric, title in zip(axes, ['validation_rmse_mwh', 'test_rmse_mwh'],
                                   ['2024 pooled validation', '2025 matched holdout']):
        table = results.pivot(index='model', columns='version', values=metric).loc[MODEL_ORDER] / 1000
        label_bars(axis, x - .18, table['Baseline'], BLUE)
        label_bars(axis, x + .18, table['Baseline + DC'], TEAL)
        axis.set(title=title, xticks=x, xticklabels=MODEL_ORDER)
        format_axes(axis)
        axis.set_ylim(0, 525)
    axes[0].set_ylabel('RMSE (thousand MWh)')
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                            plt.Rectangle((0, 0), 1, 1, color=TEAL)],
                   labels=['Baseline', 'Baseline + data centers'], loc='upper left',
                   frameon=False, fontsize=9)
    figure.savefig(FIGURES / 'data_center_rmse_comparison.png', dpi=200, facecolor='white')
    plt.close(figure)


def pca_loadings():
    loadings = pd.read_csv(RESULTS / 'pca' / 'pca_loadings.csv', index_col=0).iloc[:, :4]
    variance = pd.read_csv(RESULTS / 'pca' / 'pca_explained_variance.csv')
    names = ['Log GDP', 'Log households', 'Retail jobs / household',
             'Manufacturing jobs / household', 'Accommodation & food jobs / household',
             'Cooling degree days', 'Heating degree days', 'Commercial electricity price']
    figure, axis = plt.subplots(figsize=(9.2, 5.2), layout='constrained')
    limit = float(loadings.abs().max().max())
    image = axis.imshow(loadings, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    axis.set(yticks=np.arange(len(names)), yticklabels=names,
             xticks=np.arange(4), xticklabels=[
                 f'PC{i+1}\n({variance.Explained_Variance_Pct.iloc[i]:.1f}%)' for i in range(4)],
             title='State-profile PCA: component weights')
    axis.tick_params(length=0, pad=8)
    for (row, column), value in np.ndenumerate(loadings.to_numpy()):
        axis.text(column, row, f'{value:.2f}', ha='center', va='center', fontsize=10,
                  color='white' if abs(value) > .45 else INK)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.colorbar(image, ax=axis, shrink=.85, label='Component weight')
    figure.savefig(FIGURES / 'pca_state_profile_loadings.png', dpi=200, facecolor='white')
    plt.close(figure)


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': INK, 'axes.labelcolor': INK,
                         'axes.titleweight': 'semibold', 'axes.titlepad': 14,
                         'figure.facecolor': 'white', 'savefig.bbox': 'tight'})
    FIGURES.mkdir(exist_ok=True)
    baseline_comparison()
    data_center_comparison()
    pca_loadings()


if __name__ == '__main__':
    main()
