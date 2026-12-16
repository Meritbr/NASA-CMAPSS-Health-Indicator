"""FD001: Adaptive Lasso + healthy PCA + PC1/T2 + NNLS + fixed EWMA.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.decomposition import PCA
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

# Parameters
ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / 'data' / 'train_FD001.txt'
TEST_FILE = ROOT / 'data' / 'test_FD001.txt'
OUTPUT_DIR = ROOT / 'output' / 'Export'

HEALTHY_WINDOW = 30  # First 30 cycles of each training engine.
FAILURE_WINDOW = 5  # Last 5 cycles for PC1 direction.
PCA_VARIANCE = 0.95  # Retain at least 95% of healthy variance.
SEED = 42  # Reproducible 80/20 engine split.
ADAPTIVE_GAMMA = 0.5  # Adaptive Lasso penalty weights.
LASSO_FAILURE_TARGET = 10.0  # Adaptive Lasso target, not a final HI threshold.

# Causal smoothing settings.
ROLLING_WINDOW = 15  # Trailing mean after NNLS; set to 1 to disable. ; only uses current and past values.
EWMA_SPANS = [40]  # Fixed EWMA spans to compare.

# Engine selections for exporting
EXPORT_ENGINES = [1, 22, 24]  # Individual historical engine graphs.
EXPORT_TEST_ENGINES = [45, 46, 70]  # Individual test graphs.
COMBINED_TRAIN_ENGINES = list(range(1, 21))
COMBINED_VALIDATION_ENGINES = []  # Empty list means all in this group.
COMBINED_TEST_ENGINES = list(range(1, 21))

SENSORS = [f'sensor_{n}' for n in range(1, 22)]
COLUMNS = ['engine_id', 'cycle'] + [f'setting_{n}' for n in range(1, 4)] + SENSORS

#importing from excel

def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Data not found: {path}')
    if path.suffix.lower() in ('.xlsx', '.xls'):
        data = pd.read_excel(path, header=None)
    else:
        data = pd.read_csv(path, header=None,
                           sep=r'\s+' if path.suffix.lower() == '.txt' else ',')
    data = data.dropna(axis=1, how='all').dropna(axis=0, how='all')
    if data.shape[1] != 26:
        raise ValueError(f'Expected 26 columns, found {data.shape[1]}')
    if pd.to_numeric(data.iloc[0], errors='coerce').isna().any():
        data = data.iloc[1:].copy()
    data.columns = COLUMNS
    data = data.apply(pd.to_numeric, errors='raise')
    if data.isna().any().any() or data.duplicated(['engine_id', 'cycle']).any():
        raise ValueError('Missing data or duplicated engine/cycle records')
    data[['engine_id', 'cycle']] = data[['engine_id', 'cycle']].astype(int)
    return data.sort_values(['engine_id', 'cycle']).reset_index(drop=True)

# Create a quadratic model of operating cycles.

def quadratic_basis(cycles: np.ndarray) -> np.ndarray:
    # Fit the sensor trend using a quadratic curve in operating time.
    t = np.asarray(cycles, dtype=float) / 100.0
    return np.column_stack([np.ones_like(t), t, t ** 2])  # Constant, linear and quadratic terms.

# this is where we start filtering the sensors on if they contain useful degredation information or not.
# adaptive lasso is the function that does the calculation.

def adaptive_lasso_select(training: pd.DataFrame):
    """Select degradation related sensors using the earlier Kim et al. method using Adaptive Lasso
    to filter sensors based on having useful information regarding degredation.
    One caveat, sensor 2 can show degredation in engine 22 however it doesnt show in engine 46.
    however, sensor 2 can still contain useful information regarding the degredation state."""

    # Keep sensors that vary during healthy operation.
    healthy = training.groupby('engine_id', sort=False).head(HEALTHY_WINDOW)

    candidates = [
        s for s in SENSORS
        if training[s].nunique() > 1 and healthy[s].var() > 1e-12  # Remove constant or nearly constant sensors.
    ]
    # Standardize logged candidate sensors, using only the training engines.
    log_data = np.log(training[candidates].to_numpy(dtype=float))
    log_scaler = StandardScaler().fit(log_data)
    scaled = log_scaler.transform(log_data)
    transformed = training[['engine_id', 'cycle']].copy()
    transformed[candidates] = scaled

    # Fit sensor trends for each training engine,
    # estimate their values at the final cycle, and prepare the data for Adaptive Lasso.
    rows, targets = [], []
    for _, engine in transformed.groupby('engine_id', sort=False):
        cycles = engine.cycle.to_numpy(dtype=float)
        if len(cycles) < 4:
            raise ValueError('Each training engine needs at least 4 cycles')
        design = quadratic_basis(cycles)
        coefficients = np.linalg.lstsq(design, engine[candidates].to_numpy(), rcond=None)[0]
        failure_basis = quadratic_basis([cycles[-1]])[0]
        failure_estimates = failure_basis @ coefficients
        leverage = float(failure_basis @ np.linalg.pinv(design.T @ design) @ failure_basis)
        if leverage <= 0:
            raise ValueError('Nonpositive regression leverage')
        rows.append(failure_estimates / np.sqrt(leverage))
        targets.append(LASSO_FAILURE_TARGET / np.sqrt(leverage))

    a = np.vstack(rows)
    b = np.asarray(targets)

    # OLS estimates provide a different penalty strength for each sensor.
    ols = np.linalg.lstsq(a, b, rcond=None)[0]
    penalty = np.maximum(np.abs(ols), 1e-6) ** (-ADAPTIVE_GAMMA)
    a_weighted = a / penalty

    # Choose the Lasso strength with cross-validation across training engines.
    alpha_max = np.max(np.abs(a_weighted.T @ b)) / len(b)
    if alpha_max <= 0:
        raise ValueError('No usable signal for Adaptive Lasso')
    alphas = alpha_max * np.logspace(-5, 0, 80)
    folds = min(5, len(b))
    if folds < 3:
        raise ValueError('Need at least 3 training engines for Adaptive Lasso')
    lasso = LassoCV(alphas=alphas,
                    cv=KFold(n_splits=folds, shuffle=True, random_state=SEED),
                    fit_intercept=False, max_iter=100000, tol=1e-6)
    lasso.fit(a_weighted, b)
    weights = lasso.coef_ / penalty
    selected = [sensor for sensor, weight in zip(candidates, weights)
                if abs(weight) > 1e-8]

    coefficients = pd.DataFrame({
        'sensor': candidates,
        'ols_weight': ols,
        'adaptive_lasso_weight': weights,
        'selected': [sensor in selected for sensor in candidates],
    })
    if len(selected) < 1:
        raise ValueError(
            'Adaptive Lasso selected no sensors. Inspect the selection coefficients.'
        )
    if len(selected) == 1:
        print('WARNING: Only one sensor selected. PCA has one component; PC2 is zero.')
    return selected, coefficients

#PCA, PC1, PC2 and T2 are calculated in this function using the sensors that were filtered by adaptive lasso.


class DirectionalPCAT2:
    """Using adaptive lasso selected sensors for healthy PCA and the original NNLS fusion."""

    def fit(self, training: pd.DataFrame):
        self.sensors, self.lasso_coefficients = adaptive_lasso_select(training)
        healthy = training.groupby('engine_id', sort=False).head(HEALTHY_WINDOW)
        if any(healthy[s].var() <= 1e-12 for s in self.sensors):
            raise ValueError('A Lasso-selected sensor has near-zero healthy variance; PCA is unstable')

#Normalizing values

        self.scaler = StandardScaler().fit(healthy[self.sensors])
        self.pca = PCA(n_components=PCA_VARIANCE).fit(
            self.scaler.transform(healthy[self.sensors]))
        pc1_h, logt2_h = self.features(healthy)
        pc1_t, logt2_t = self.features(training)

#PC1

        reference = training[['engine_id', 'cycle']].copy()
        reference['PC1'] = pc1_t
        shifts = [float(group.PC1.tail(FAILURE_WINDOW).median()
                        - group.PC1.head(HEALTHY_WINDOW).median())
                  for _, group in reference.groupby('engine_id', sort=False)]
        self.pc1_sign = 1.0 if np.median(shifts) >= 0 else -1.0
#PC2
        healthy_directional = np.column_stack((self.pc1_sign * pc1_h, logt2_h))
        train_directional = np.column_stack((self.pc1_sign * pc1_t, logt2_t))
        self.dir_scaler = StandardScaler().fit(healthy_directional)
        x = self.dir_scaler.transform(train_directional)

        # Learn relative lifetime using complete historical training engines only.
        target = np.empty(len(training), dtype=float)
        sample_weights = np.empty(len(training), dtype=float)
        for _, indices in training.groupby('engine_id', sort=False).indices.items():
            cycles = training.iloc[indices].cycle.to_numpy(dtype=float)
            target[indices] = (cycles - cycles[0]) / max(cycles[-1] - cycles[0], 1.0)
            sample_weights[indices] = 1.0 / len(indices)

        mean_x = np.average(x, axis=0, weights=sample_weights)
        mean_y = float(np.average(target, weights=sample_weights))
        sqrt_weights = np.sqrt(sample_weights)
        self.weights, _ = nnls((x - mean_x) * sqrt_weights[:, None],
                               (target - mean_y) * sqrt_weights)
        if not np.any(self.weights > 1e-10):
            raise ValueError('Directional fusion learned no positive weights')
        self.intercept = mean_y - float(mean_x @ self.weights)
        return self
#T2
    def features(self, data: pd.DataFrame):
        z = self.scaler.transform(data[self.sensors])
        scores = self.pca.transform(z)
        t2 = np.sum(scores ** 2 / self.pca.explained_variance_, axis=1)
        return scores[:, 0], np.log1p(t2)

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        pc1, logt2 = self.features(data)
        features = self.dir_scaler.transform(
            np.column_stack((self.pc1_sign * pc1, logt2)))
        z = self.scaler.transform(data[self.sensors])
        scores = self.pca.transform(z)
        t2 = np.expm1(logt2)
        result = data[['engine_id', 'cycle']].reset_index(drop=True).copy()
        result['PC1'] = pc1
        result['PC2'] = scores[:, 1] if scores.shape[1] > 1 else np.zeros(len(scores))
        result['T2'] = t2
        result['directional_fusion_raw'] = self.intercept + features @ self.weights
        return result


def smoothing_columns() -> list[str]:
    return [f'ewma_{span}' for span in EWMA_SPANS]


def method_label(column: str) -> str:
    return f'Fixed EWMA span {column.split("_")[-1]}'


def add_hi_curves(data: pd.DataFrame) -> pd.DataFrame:
    """Apply trailing mean and fixed EWMA. """
    result = data.sort_values(['engine_id', 'cycle']).reset_index(drop=True).copy()
    result['rolling_NNLS'] = result.groupby('engine_id', sort=False)[
        'directional_fusion_raw'].transform(
            lambda x: x.rolling(ROLLING_WINDOW, min_periods=1, center=False).mean())
    for span in EWMA_SPANS:
        result[f'ewma_{span}'] = result.groupby('engine_id', sort=False)[
            'rolling_NNLS'].transform(lambda x: x.ewm(span=span, adjust=False).mean())
    return result


def monotonicity_metrics(changes: np.ndarray):
    """Signed monotonicity and non-decreasing fraction."""
    n = len(changes)
    up = int(np.sum(changes > 1e-9))
    down = int(np.sum(changes < -1e-9))
    if not n:
        return np.nan, np.nan, down
    return (up - down) / n, (n - down) / n, down


def calculate_prognosability(failure_hi: np.ndarray, hi_change: np.ndarray) -> float:
    """Compare failure endpoints across at least two completed engines."""
    typical_rise = np.abs(hi_change).mean() if len(hi_change) else np.nan
    if len(failure_hi) < 2 or not typical_rise > 1e-8:
        return np.nan
    return float(np.exp(-np.std(failure_hi, ddof=0) / typical_rise))


def metric_columns():
    return ['directional_fusion_raw', 'rolling_NNLS'] + smoothing_columns()


def validation_metrics(validation: pd.DataFrame):
    """Evaluate complete held-out histories, never used to fit the model."""
    rows, summary = [], []
    # Include the unsmoothed fusion as a baseline for all EWMA settings.
    for column in metric_columns():
        method = 'raw_NNLS' if column == 'directional_fusion_raw' else column
        records, profiles = [], []
        for engine_id, engine in validation.groupby('engine_id', sort=True):
            engine = engine.sort_values('cycle')
            values = engine[column].to_numpy(dtype=float)
            changes = np.diff(values)
            n = len(changes)
            mono, non_decreasing, down = monotonicity_metrics(changes)
            record = {
                'method': method,
                'engine_id': int(engine_id),
                # Signed monotonicity: increasing is positive, decreasing negative.
                'monotonicity': mono,
                'non_decreasing_fraction': non_decreasing,
                'downward_steps': down,
                'largest_drop': max(0.0, -float(changes.min())) if n else 0.0,
                'total_downward_movement': float(-changes[changes < 0].sum()),
                'initial_HI': float(values[0]),
                'failure_HI': float(values[-1]),
                'HI_change': float(values[-1] - values[0]),
            }
            records.append(record)
            # Resample complete lifetimes ONLY for retrospective trendability scoring.
            # This does not change HI calculations, published values or plots.
            if n:
                cycles = engine.cycle.to_numpy(dtype=float)
                relative_age = (cycles - cycles[0]) / (cycles[-1] - cycles[0])
                profiles.append(np.interp(np.linspace(0, 1, 50), relative_age, values))

        frame = pd.DataFrame(records)
        rows.extend(records)
        ends = frame.failure_HI.to_numpy()
        endpoint_sd = float(np.std(ends, ddof=0))
        prognosability = calculate_prognosability(ends, frame.HI_change.to_numpy())
        # Match the previous signed minimum-pairwise-correlation definition.
        correlations = [float(np.corrcoef(a, b)[0, 1])
                        for i, a in enumerate(profiles) for b in profiles[i + 1:]
                        if np.std(a) > 1e-9 and np.std(b) > 1e-9]
        summary.append({
            'method': method,
            'validation_engines': len(frame),
            'mean_monotonicity': frame.monotonicity.mean(),
            'mean_non_decreasing_fraction': frame.non_decreasing_fraction.mean(),
            'prognosability': prognosability,
            'trendability_min_pairwise_correlation': min(correlations) if correlations else np.nan,
            'mean_failure_HI': frame.failure_HI.mean(),
            'failure_HI_sd': endpoint_sd,
            'mean_HI_change': frame.HI_change.mean(),
            'mean_total_downward_movement': frame.total_downward_movement.mean(),
            'mean_largest_drop': frame.largest_drop.mean(),
        })
    return pd.DataFrame(rows), pd.DataFrame(summary)


def export_selected_metrics(export_groups, outdir: Path):
    """Score the actual exported engines, separately for each plot selection."""
    rows, summary = [], []
    for group, engines, requested_ids in export_groups:
        actual_ids = sorted(engines.engine_id.unique())
        excluded_ids = sorted(set(requested_ids) - set(actual_ids))
        splits = '+'.join(sorted(engines.dataset_split.unique()))
        for column in metric_columns():
            method = 'raw_NNLS' if column == 'directional_fusion_raw' else column
            records = []
            for engine_id, engine in engines.groupby('engine_id', sort=True):
                engine = engine.sort_values('cycle')
                values = engine[column].to_numpy(dtype=float)
                mono, non_decreasing, _ = monotonicity_metrics(np.diff(values))
                records.append({
                    'export_group': group,
                    'dataset_split': engine.dataset_split.iloc[0],
                    'engine_id': int(engine_id),
                    'method': method,
                    'first_cycle': int(engine.cycle.iloc[0]),
                    'last_cycle': int(engine.cycle.iloc[-1]),
                    'monotonicity': mono,
                    'non_decreasing_fraction': non_decreasing,
                    'initial_HI': float(values[0]),
                    'last_observed_HI': float(values[-1]),
                })
            rows.extend(records)
            frame = pd.DataFrame(records)
            score = np.nan
            mean_mono = np.nan
            mean_non_decreasing = np.nan
            if not frame.empty:
                mean_mono = frame.monotonicity.mean()
                mean_non_decreasing = frame.non_decreasing_fraction.mean()
            # Never mistake a truncated test endpoint for an observed failure.
            if not records:
                status = 'No engines exported'
            elif 'test' in splits:
                status = 'Unavailable: test failure endpoints unknown'
            elif len(records) < 2:
                status = 'Unavailable: at least two completed engines required'
            else:
                endpoints = frame.last_observed_HI.to_numpy()
                changes = endpoints - frame.initial_HI.to_numpy()
                score = calculate_prognosability(endpoints, changes)
                status = 'Calculated' if np.isfinite(score) else 'Unavailable: negligible HI change'
            summary.append({
                'export_group': group,
                'dataset_split': splits,
                'method': method,
                'engines': len(records),
                'mean_monotonicity': mean_mono,
                'mean_non_decreasing_fraction': mean_non_decreasing,
                'prognosability': score,
                'prognosability_status': status,
                'excluded_engine_ids': ','.join(map(str, excluded_ids)),
            })
    # Explicit columns keep the CSV readable even when no engines are selected.
    columns = ['export_group', 'dataset_split', 'engine_id', 'method',
               'first_cycle', 'last_cycle', 'monotonicity',
               'non_decreasing_fraction', 'initial_HI', 'last_observed_HI']
    pd.DataFrame(rows, columns=columns).to_csv(outdir / 'exported_engines_metrics.csv', index=False)
    pd.DataFrame(summary).to_csv(outdir / 'exported_engines_metrics_summary.csv', index=False)


def check_prefixes(model: DirectionalPCAT2, data: pd.DataFrame,
                   full: pd.DataFrame, group: str) -> pd.DataFrame:
    """Recalculate shortened histories and compare already observed values."""
    # Check all statistical features, trailing means and EWMA values.
    columns = [c for c in full.select_dtypes(include=[np.number]).columns
               if c not in ('engine_id', 'cycle')]
    records = []
    for engine_id, engine in data.groupby('engine_id', sort=True):
        engine = engine.sort_values('cycle')
        expected = full[full.engine_id == engine_id].set_index('cycle')
        for fraction in (0.4, 0.6, 0.8):
            count = max(1, int(len(engine) * fraction))
            if count >= len(engine):
                continue
            prefix = add_hi_curves(model.predict(engine.iloc[:count])).set_index('cycle')
            reference = expected.loc[prefix.index, columns].to_numpy()
            actual = prefix[columns].to_numpy()
            differences = np.abs(actual - reference)
            finite = differences[np.isfinite(differences)]
            records.append({
                'dataset': group,
                'engine_id': int(engine_id),
                'last_observed_cycle': int(prefix.index[-1]),
                'max_abs_difference': float(finite.max()) if finite.size else 0.0,
                'passed': bool(np.allclose(actual, reference, rtol=1e-10, atol=1e-10, equal_nan=True)),
            })
    return pd.DataFrame(records, columns=['dataset', 'engine_id', 'last_observed_cycle',
                                         'max_abs_difference', 'passed'])


def choose_engines(data: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    """An empty selection means all engines in this dataset group."""
    if not ids:
        return data
    return data[data.engine_id.isin(ids)].copy()


def plot_engine(engine: pd.DataFrame, output: Path, group: str):
    """Compare raw NNLS, the trailing mean and the fixed EWMA curves."""
    engine_id = int(engine.engine_id.iloc[0])
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(engine.cycle, engine.directional_fusion_raw,
            color='#2B7DAF', linewidth=0.9, alpha=0.4, label='Raw NNLS')
    ax.plot(engine.cycle, engine.rolling_NNLS, color='#2B7DAF',
            linewidth=1.0, alpha=0.75, linestyle='--',
            label=f'{ROLLING_WINDOW}-cycle trailing mean')
    colors = ['#23865D', '#303030', '#4D9A95', '#707AA5']
    for i, span in enumerate(EWMA_SPANS):
        ax.plot(engine.cycle, engine[f'ewma_{span}'], color=colors[i % len(colors)],
                linewidth=1.6, label=method_label(f'ewma_{span}'))
    ax.set(title=f'{group} engine {engine_id}: NNLS + fixed EWMA',
           xlabel='Operating cycle', ylabel='Degradation HI')
    ax.grid(alpha=0.25)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_combined(data: pd.DataFrame, output: Path, group: str, column: str):
    """Plot actual HI values at their observation cycles, no interpolation."""
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(13, 7))
    for engine_id, engine in data.groupby('engine_id', sort=True):
        engine = engine.sort_values('cycle')
        ax.plot(engine.cycle, engine[column], lw=1.6, label=f'Engine {engine_id}')
    ax.set(title=f'{group}: {method_label(column)}',
           xlabel='Operating cycle', ylabel='Degradation HI')
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_diagnostics(engine: pd.DataFrame, output: Path):
    engine_id = int(engine.engine_id.iloc[0])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    scatter = ax.scatter(engine.PC1, engine.PC2, c=engine.cycle,
                         cmap='viridis', s=16)
    ax.plot(engine.PC1, engine.PC2, alpha=0.2, color='gray')
    ax.set(xlabel='PC1 score', ylabel='PC2 score', title='PCA score trajectory')
    fig.colorbar(scatter, ax=ax, label='Operating cycle')

    ax = axes[0, 1]
    ax.plot(engine.cycle, engine.PC1, color='#397CC1', lw=1.5)
    ax.set(xlabel='Operating cycle', ylabel='PC1', title='Principal component 1')

    ax = axes[1, 0]
    ax.plot(engine.cycle, engine.T2, color='#7853B0', lw=1.5)
    ax.set(xlabel='Operating cycle', ylabel='T²', title="Hotelling's T²")

    ax = axes[1, 1]
    ax.plot(engine.cycle, engine.directional_fusion_raw,
            color='#167D7F', lw=1.5)
    ax.set(xlabel='Operating cycle', ylabel='Directional fusion score',
           title='Raw directional PC1 + T² fusion')

    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle(f'Engine {engine_id}: PCA and statistical feature diagnostics')
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_pca_variance(model: DirectionalPCAT2, output: Path):
    variance = model.pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(np.arange(1, len(variance) + 1), variance, alpha=0.7,
           label='Individual variance')
    ax.plot(np.arange(1, len(variance) + 1), np.cumsum(variance),
            'o-', color='#D97736', label='Cumulative variance')
    ax.set(xlabel='Principal component', ylabel='Explained variance ratio',
           title='Healthy-state PCA explained variance')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=TRAIN_FILE)
    parser.add_argument('--test', type=Path, default=TEST_FILE)
    parser.add_argument('--outdir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if not EWMA_SPANS or any(not isinstance(s, int) or s < 1 for s in EWMA_SPANS):
        raise ValueError('EWMA_SPANS must contain positive integers.')
    if len(set(EWMA_SPANS)) != len(EWMA_SPANS):
        raise ValueError('EWMA_SPANS must not contain duplicates.')
    if not isinstance(ROLLING_WINDOW, int) or ROLLING_WINDOW < 1:
        raise ValueError('ROLLING_WINDOW must be a positive integer.')
    plot_dir = args.outdir / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Split complete engine histories before training.
    dataset = load_data(args.input)
    train_ids, validation_ids = train_test_split(
        np.sort(dataset.engine_id.unique()), test_size=0.2, random_state=SEED)
    assert set(train_ids).isdisjoint(validation_ids)
    training = dataset[dataset.engine_id.isin(train_ids)].reset_index(drop=True)
    validation = dataset[dataset.engine_id.isin(validation_ids)].reset_index(drop=True)

    # Fit the original model once. Do not retrain for each span or test engine.
    model = DirectionalPCAT2().fit(training)
    training_hi = add_hi_curves(model.predict(training))
    validation_hi = add_hi_curves(model.predict(validation))
    training_hi['dataset_split'] = 'training'
    validation_hi['dataset_split'] = 'validation'

    # Export engine IDs and the fitted model's sensor/feature weights.
    pd.DataFrame({'engine_id': sorted(train_ids)}).to_csv(
        args.outdir / 'training_engine_ids.csv', index=False)
    pd.DataFrame({'engine_id': sorted(validation_ids)}).to_csv(
        args.outdir / 'validation_engine_ids.csv', index=False)
    pd.DataFrame({'sensor': model.sensors}).to_csv(
        args.outdir / 'selected_sensors.csv', index=False)
    model.lasso_coefficients.to_csv(args.outdir / 'adaptive_lasso_coefficients.csv', index=False)
    pd.DataFrame({'feature': ['oriented_PC1', 'log1p_T2'],
                  'nnls_weight': model.weights}).to_csv(
        args.outdir / 'directional_fusion_weights.csv', index=False)

    # Score all validation engines, independent of plot selections.
    validation_hi.to_csv(args.outdir / 'validation_all_engines_HI.csv', index=False)
    by_engine, summary = validation_metrics(validation_hi)
    by_engine.to_csv(args.outdir / 'validation_metrics_by_engine.csv', index=False)
    summary.to_csv(args.outdir / 'validation_metrics_summary.csv', index=False)
    checks = [check_prefixes(model, validation, validation_hi, 'validation')]

    # Individual historical engine comparison and statistical feature graphs.
    historical_hi = pd.concat([training_hi, validation_hi], ignore_index=True)
    selected = choose_engines(historical_hi, EXPORT_ENGINES)
    selected.to_csv(args.outdir / 'selected_engines_HI.csv', index=False)
    export_groups = [('individual_historical', selected, EXPORT_ENGINES)]
    plot_pca_variance(model, plot_dir / 'pca_explained_variance.png')
    for engine_id, engine in selected.groupby('engine_id', sort=True):
        engine = engine.sort_values('cycle')
        group = engine.dataset_split.iloc[0].capitalize()
        plot_engine(engine, plot_dir / f'engine_{engine_id}_HI.png', group)
        plot_diagnostics(engine, plot_dir / f'engine_{engine_id}_statistical_features.png')

    # Combined graphs for each smoothing span.
    groups = [
        ('training', choose_engines(training_hi, COMBINED_TRAIN_ENGINES), COMBINED_TRAIN_ENGINES),
        ('validation', choose_engines(validation_hi, COMBINED_VALIDATION_ENGINES), COMBINED_VALIDATION_ENGINES),
    ]

    # Apply the same trained model to the separate, truncated test histories.
    if args.test.exists():
        test = load_data(args.test)
        test_hi = add_hi_curves(model.predict(test))
        test_hi['dataset_split'] = 'test'
        test_hi.to_csv(args.outdir / 'test_engines_HI.csv', index=False)
        checks.append(check_prefixes(model, test, test_hi, 'test'))
        selected_test = choose_engines(test_hi, EXPORT_TEST_ENGINES)
        selected_test.to_csv(args.outdir / 'test_selected_engines_HI.csv', index=False)
        export_groups.append(('individual_test', selected_test, EXPORT_TEST_ENGINES))
        for engine_id, engine in selected_test.groupby('engine_id', sort=True):
            engine = engine.sort_values('cycle')
            plot_engine(engine, plot_dir / f'test_engine_{engine_id}_HI.png', 'Test')
            plot_diagnostics(engine, plot_dir / f'test_engine_{engine_id}_statistical_features.png')
        groups.append(('test', choose_engines(test_hi, COMBINED_TEST_ENGINES), COMBINED_TEST_ENGINES))
    else:
        warnings.warn(f'Test dataset not found; skipping test HI: {args.test}')

    for group, engines, requested_ids in groups:
        export_groups.append((f'combined_{group}', engines, requested_ids))
        for column in smoothing_columns():
            plot_combined(engines, plot_dir / f'{group}_combined_{column}.png',
                          group.capitalize() + ' engines', column)

    # Report scores for every actual individual and combined export selection.
    export_selected_metrics(export_groups, args.outdir)


if __name__ == '__main__':
    main()
