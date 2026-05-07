import joblib
import optuna.visualization as vis
import matplotlib.pyplot as plt
from plotly.subplots import make_subplots
import numpy as np

def load_study(filepath):
    study = joblib.load(filepath)
    return study

def metrics(study):
    successful_trials = [t for t in study.trials if not (np.isnan(t.value) or np.isinf(t.value))]
    failed_trials = [t for t in study.trials if np.isnan(t.value) or np.isinf(t.value)]

    print('Optimization complete')
    print(f"Successful: {len(successful_trials)}/{len(study.trials)}")
    print(f"Best Trial: {study.best_trial.number}")
    print(f"Best Validation Loss: {study.best_trial.value}")
    print(f"Best Hyperparameters: {study.best_trial.params}")

def plot_study(study):
    fig = vis.plot_optimization_history(study)
    fig.update_layout(
        title=dict(
            text="Optimization History", 
            x=0.5, 
            xanchor='center'
        ),
        template="simple_white",
        font=dict(
            family="DejaVu Sans",
            size=12,
            color="black"
        ),
        width=700,
        height=500,
        legend=dict(
            title=None,
            bgcolor="white",
            bordercolor="black",
            borderwidth=1,
            font=dict(size=10),
            x=1.0,
            y=1.0
        )
    )
    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor='#e0e0e0',
        zeroline=False,
        showline=True,
        linewidth=1,
        linecolor='black',
        ticks='outside',
        tickwidth=1,
        ticklen=5,
        mirror=False
    )
    fig.update_traces(marker=dict(size=5), line=dict(width=1.5))
    fig.write_image('/app/src/CLASSIFICATION/PLOTS/optimization_history.pdf', format='pdf')

    fig = vis.plot_param_importances(study)
    fig.update_layout(
        title=dict(
            text="Hyperparameter Importances", 
            x=0.5, 
            xanchor='center'
        ),
        template="simple_white",
        font=dict(
            family="DejaVu Sans",
            size=12,
            color="black"
        ),
        width=700,
        height=500,
        legend=dict(
            title=None,
            bgcolor="white",
            bordercolor="black",
            borderwidth=1,
            font=dict(size=10),
            x=1.0,
            y=1.0
        ),
        margin=dict(l=60, r=40, t=60, b=40)
    )
    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor='#e0e0e0',
        zeroline=False,
        showline=True,
        linewidth=1,
        linecolor='black',
        ticks='outside',
        tickwidth=1,
        ticklen=5,
        mirror=False
    )
    fig.update_yaxes(
        showgrid=False,
        gridwidth=1,
        gridcolor='#e0e0e0',
        zeroline=False,
        showline=True,
        linewidth=1,
        linecolor='black',
        ticks='outside',
        tickwidth=1,
        ticklen=5, 
        mirror=False
    )
    fig.update_traces(
        marker=dict(
            line=dict(width=1, color='black'),
        )
    )
    fig.write_image('/app/src/CLASSIFICATION/PLOTS/param_importances.pdf', format='pdf')

    fig = vis.plot_parallel_coordinate(study)
    fig.update_layout(
        title=dict(
            text="Parallel Coordinate Plot", 
            x=0.5, 
            xanchor='center'
        ),
        template="simple_white",
        font=dict(
            family="DejaVu Sans",
            size=12,
            color="black"
        ),
        width=1000,
        height=600,
        legend=dict(
            title=None,
            bgcolor="white",
            bordercolor="black",
            borderwidth=1,
            font=dict(size=10),
            x=1.0,
            y=1.0
        ),
        margin=dict(l=80, r=80, t=80, b=120)
    )
    fig.write_image('/app/src/CLASSIFICATION/PLOTS/parallel_coordinate.pdf', format='pdf')

    n = len(study.best_trial.params)
    cols = 6
    rows = math.ceil(n / cols)

    fig = make_subplots(rows=rows, cols=cols, subplot_titles=list(study.best_trial.params.keys()), horizontal_spacing=0.1, vertical_spacing=0.15)

    for i, param in enumerate(list(study.best_trial.params.keys())):
        row = (i // cols) + 1
        col = (i % cols) + 1
        slice_fig = vis.plot_slice(study, params=[param])
        for trace in slice_fig.data:
            fig.add_trace(trace, row=row, col=col)

    fig.update_layout(
        template="simple_white",
        font=dict(
            family="DejaVu Sans",
            size=12,
            color="black"
        ),
        width=300 * cols,
        height=300 * rows,
        showlegend=False,
        margin=dict(l=50, r=20, t=50, b=20),
        title=dict(
            text="Slice plot for all hyperparameters",
            x=0.5,
            xanchor='center'
        )
    )

    fig.write_image('/app/src/CLASSIFICATION/PLOTS/slice.pdf', format='pdf')

    fig = vis.plot_contour(study, params=['conv1', 'conv2', 'conv3', 'conv4'])
    fig.update_layout(
        template="simple_white",
        font=dict(
            family="DejaVu Sans",
            size=12,
            color="black"
        ),
        width=1000,
        height=1000,
        showlegend=False,
        margin=dict(l=60, r=40, t=60, b=40),
        title=dict(
            text="Contour Plot",
            x=0.5,
            xanchor='center'
        )
    )
    fig.write_image('/app/src/CLASSIFICATION/PLOTS/contour.pdf', format='pdf')