"""
Behavioral Classification and Prediction Pipeline
==================================================

This module implements machine learning pipelines for classifying animal behavior
from signal data using various approaches:
- Random Forest classification
- CNN-based single point classification
- CNN-based sequence classification
- Predictive behavior modeling

Functions support data loading, preprocessing, hyperparameter optimization,
model training, and evaluation.
"""

from UTILS.Data_loading.behavior_load import *
from UTILS.Data_loading.signal_load import *
from UTILS.Data_loading.utils import *
from UTILS.CNN.class_weights import *
from UTILS.CNN.optimization_utils import *
from UTILS.plotting import *
from UTILS.data_creation import *
from PREPROCESSING.CODE.step_removal import *
from PREPROCESSING.CODE.signal_quality_indices import *
from PREPROCESSING.CODE.alternative_preprocessing import *
from CLASSIFICATION.single_point_classification import *
from CLASSIFICATION.sequence_full_class import *
from CLASSIFICATION.sequence_data import *
from CLASSIFICATION.predictive_task import *
import pandas as pd
import joblib
from sklearn.feature_selection import SequentialFeatureSelector
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
import optuna
from optuna.integration import PyTorchLightningPruningCallback
from sklearn.preprocessing import MinMaxScaler 

def cnn_single_point_with_optimization(behavior_data, signal_data, preprocessing='original', n_trials=50):
    """
    CNN single point classification with Optuna hyperparameter optimization.
    
    Performs hyperparameter tuning for CNN architecture, learning rate, and
    regularization using Optuna and PyTorch Lightning.
    
    Args:
        behavior_data: Behavioral annotation data
        signal_data: Raw signal measurements
        preprocessing (str): Preprocessing method (default: 'original')
        n_trials (int): Number of optimization trials (default: 50)
    """
    # CLASSIFICATION PIPELINE FOR CNN SINGLE POINT WITH OPTIMIZATION

    # DATA CREATE AND LOAD
    filepath = f'/app/src/CLASSIFICATION/DATA/cnn_processed_data_{preprocessing}.csv'
    data = create_or_load_data_single(behavior_data, signal_data, preprocessing='original', filepath=filepath, create=False)

    X, y = split_data_single(data)

    # DATA MODULE FOR LIGHTNING
    data_module = CustomData(X, y, batch_size=8)
    data_module.setup('fit')   

    # CLASS WEIGHTS
    class_weights = class_weights_calc(data_module, y)

    def objective(trial, data_module, class_weights):
        # LEARNING RATE
        lr = trial.suggest_float('lr', 1e-7, 1e-1, log=True)

        # REGULARIZATION
        dropout1 = trial.suggest_float('dropout1', 0.2, 0.5, log=True)
        dropout2 = trial.suggest_float('dropout2', 0.1, 0.4, log=True)

        # CHANNELS
        conv1 = trial.suggest_categorical('conv1', [32, 64, 128, 256])
        conv2 = trial.suggest_categorical('conv2', [64, 128, 256, 512])
        conv3 = trial.suggest_categorical('conv3', [128, 256, 512])
        conv4 = trial.suggest_categorical('conv4', [128, 256, 512])

        # FILTER PARAMS
        kernel_size = trial.suggest_categorical('kernel_size', [3, 5, 7, 9, 11])
        dilation_baseline = trial.suggest_categorical('dilation_baseline', [1, 2, 4, 6])

        # CLASSIFIATION SIZES
        mid = trial.suggest_categorical('mid', [64, 128, 256])
        low = trial.suggest_categorical('low', [32, 64, 128])

        hyparams = {
            'lr': lr,
            'dropout1': dropout1,
            'dropout2': dropout2,
            'conv1': conv1,
            'conv2': conv2,
            'conv3': conv3,
            'conv4': conv4,
            'kernel_size': kernel_size,
            'dilation_baseline': dilation_baseline,
            'mid': mid,
            'low': low
        }

        pruning_callback = PyTorchLightningPruningCallback(trial, monitor="val_loss")

        model = CNN(class_weights=class_weights, **hyparams) 
        trainer = pl.Trainer(
            max_epochs=100,
            accelerator='gpu',
            devices=1,
            callbacks=[pruning_callback],
            logger=False,
            enable_progress_bar=False
        )

        try:
            trainer.fit(model, datamodule=data_module)
            val_loss = trainer.callback_metrics.get('val_loss')
            if val_loss is None:
                return float('inf')
            return val_loss.item()
        except Exception as e:
            print(f"Trial {trial.number} failed: {e}")
            return float('inf')

    # CREATE STUDY AND OPTIMIZE
    study = optuna.create_study(
        direction='minimize',
        study_name=f'cnn_{preprocessing}_optim'
    )
    study.optimize(lambda trial: objective(trial, data_module, class_weights), n_trials=n_trials, show_progress_bar=True)

    # SAVE STUDY
    joblib.dump(study, f'/app/src/CLASSIFICATION/oputna_study_cnn_single_point_{preprocessing}.pkl')  

def cnn_single_point(behavior_data, signal_data, preprocessing='original', study=None):
    """
    CNN single point classification pipeline.
    
    Trains and evaluates a CNN model on single point behavioral classification.
    Can use optimized hyperparameters from an Optuna study or default values.
    
    Args:
        behavior_data: Behavioral annotation data
        signal_data: Raw signal measurements
        preprocessing (str): Preprocessing method (default: 'original')
        study (optuna.Study): Optional Optuna study with best hyperparameters
    """
    # CLASSIFICATION PIPELINE FOR CNN SINGLE POINT

    # DATA CREATE AND LOAD
    filepath = f'/app/src/CLASSIFICATION/DATA/cnn_processed_data_{preprocessing}.csv'
    data = create_or_load_data_single(behavior_data, signal_data, preprocessing='original', filepath=filepath, create=False)

    X, y = split_data_single(data)

    # DATA MODULE FOR LIGHTNING
    data_module = CustomData(X, y, batch_size=8)
    data_module.setup('fit')

    
    # CALLBACKS
    checkpoint_callback = ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=1, dirpath='/app/src/TEST/logs_single/', filename='cnn-{epoch:02d}-{val_loss:.2f}')
    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=0.001, patience=15, verbose=True, mode="min")

    # CLASS WEIGHTS
    class_weights = class_weights_calc(data_module, y)

    # CNN TRAINING, CHECKPOINTING AND TESTING
    if study == None:
        model = CNN(
            class_weights=class_weights, 
            conv1=64, conv2=128, conv3=256, conv4=256,
            kernel_size=7,
            dilation_base=2,
            mid=128,
            low=64,
            dropout1=0.4, dropout2=0.3,
            lr=1e-3
        )
    else:
        params = study.best_trial.params
        print(params)
        model = CNN(
            class_weights=class_weights,
            conv1=params['conv1'], conv2=params['conv2'], conv3=params['conv3'], conv4=params['conv4'],
            kernel_size=params['kernel_size'],
            dilation_base=params['dilation_baseline'],
            mid=params['mid'],
            low=params['low'],
            dropout1=params['dropout1'], dropout2=params['dropout2'],
            lr=params['lr']
        )

    trainer = pl.Trainer(
        max_epochs=100,
        logger=TensorBoardLogger(save_dir='/app/src/TEST/logs_single/', name='test_classifier'),
        log_every_n_steps=1,
        accelerator='gpu',
        devices='auto',
        callbacks=[checkpoint_callback, early_stop_callback]
    )
    trainer.fit(model, datamodule=data_module)
    best_model_path = checkpoint_callback.best_model_path
    best_model = CNN.load_from_checkpoint(best_model_path)
    trainer.test(best_model, dataloaders=data_module)

def rf(behavior_data, signal_data, preprocessing, load=True):
    """
    Random Forest classification pipeline.
    
    Trains and evaluates a Random Forest classifier on behavior data with
    automatic feature selection using sequential forward selection.
    
    Args:
        behavior_data: Behavioral annotation data
        signal_data: Raw signal measurements
        preprocessing: Preprocessing method ('original', 'IRLS', or 'MYMETHOD')
        load (bool): Whether to load existing data or create new (default: True)
    """
    #Classification Pipeline for RANDOM FOREST
    filepath = f'/app/src/TEST/processed_data_{preprocessing}.csv'
    sampled = create_or_load_data_sequence(behavior_data, signal_data, preprocessing=preprocessing, filepath=filepath, create=load)
    
    behavior_to_keep = ['Mount', 'Intromission', 'Ejaculation']
    behavior_to_remove = ['base', 'Head away from female', 'Head to female', 'unknown']
    mask = sampled['behavior'].isin(behavior_to_keep)
    sampled = sampled[mask].reset_index(drop=True)

    print(sampled.value_counts('behavior'))
    
    # TRAIN, TEST, VALIDATION SPLIT AND NORMALIZATION
    X_train, X_val, X_test, y_train, y_val, y_test = split(sampled)

    scaler = MinMaxScaler()
    scaler.set_output(transform="pandas")

    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm  = scaler.transform(X_test)
    X_val_norm   = scaler.transform(X_val)

    # PLOT LABEL DISTRIBUTIONS    
    #plot_labels_distribution(sampled['behavior_encoded'], 'behavior_distribution')

    # INIT CLF
    clf = train_random_forrest(X_train_norm, y_train, depth=4)

    # FEATURE SELECTION
    sfs = SequentialFeatureSelector(clf, n_features_to_select='auto', direction='forward', scoring='balanced_accuracy', cv=5, n_jobs=-1)
    sfs = sfs.fit(X_train_norm, y_train)

    # SELECTED FEATURES
    selected_features = X_train_norm.columns[sfs.get_support()]
    print("Selected Features:", selected_features.tolist())

    # SELECT FROM DATASET
    X_train_selected = X_train_norm[selected_features]
    X_test_selected = X_test_norm[selected_features]

    # FIT CLASSIFIER
    clf.fit(X_train_selected, y_train)

    # PREDICTION
    print("Evaluating on Training Data:")
    y_pred = evaluate_model(clf, X_train_selected, y_train)

    print("Evaluating on Test Data:")
    y_pred = evaluate_model(clf, X_test_selected, y_test)

    cm_plot_random_forest(y_test, y_pred, clf.classes_, "Random Forest", "non")

    # FEATURE SEPARATION CHECKS
    '''
    check_feature_seperation(X_train_selected, y_train)
    '''

def cnn_sequence_based(behavior_data, signal_data, preprocessing='original', load=False):
    """
    CNN sequence-based classification pipeline.
    
    Trains and evaluates a CNN model on sequence data for behavioral classification.
    Filters data to target behaviors (Mount, Intromission, Ejaculation).
    
    Args:
        behavior_data: Behavioral annotation data
        signal_data: Raw signal measurements
        preprocessing (str): Preprocessing method (default: 'original')
        load (bool): Whether to load existing data or create new (default: False)
    """
    # CLASSIFICATION PIPELINE FOR CNN SEQUENCE BASED
    filepath = f'/app/src/TEST/processed_data_{preprocessing}.csv'
    data = create_or_load_data_sequence(behavior_data, signal_data, preprocessing=preprocessing, filepath=filepath, create=load)

    behavior_to_keep = ['Mount', 'Intromission', 'Ejaculation']
    behavior_to_remove = ['base', 'Head away from female', 'Head to female', 'unknown']
    mask = data['behavior'].isin(behavior_to_keep)
    sampled = data[mask].reset_index(drop=True)

    le = LabelEncoder()
    sampled["behavior_encoded"] = le.fit_transform(sampled["behavior"])

    print(sampled.value_counts('behavior'))

    data = sampled
    print(data.value_counts('behavior'))

    data = data.drop(columns=['behavior'])

    # DATA SPLIT TO DATA AND LABELS
    X = data.drop(columns=['behavior_encoded'])
    y = data['behavior_encoded']

    # DATA MODULE FOR LIGHTNING
    data_module = CustomDataSequence(X, y, batch_size=8)
    data_module.setup('fit')

    # CLASS WEIGHTS
    class_weights = class_weights_calc(data_module, y)

    print("Class weights:", class_weights)

    # CALLBACKS
    checkpoint_callback = ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=1, dirpath='/app/src/TEST/logs_sequence/', filename='cnn_sequence-{epoch:02d}-{val_loss:.2f}')

    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=0.001, patience=30, verbose=True, mode="min")

    checkpoint_balanced_acc = ModelCheckpoint(
        monitor='val_balanced_accuracy',  # Average recall across all classes
        dirpath='checkpoints/',
        filename='cnn-{epoch:02d}-{val_balanced_accuracy:.3f}',
        save_top_k=1,
        mode='max'
    )

    early_stop = EarlyStopping(
        monitor='val_balanced_accuracy',
        patience=30,
        mode='max'
    )

    # CNN TRAINING, CHECKPOINTING AND TESTING
    model = CNN_sequence(n_features=X.shape[1], n_classes=3, class_weights=class_weights)
    trainer = pl.Trainer(
        max_epochs=1000,
        logger=TensorBoardLogger(save_dir='/app/src/TEST/logs_sequence/', name='test_classifier_sequence'),
        log_every_n_steps=1,
        accelerator='gpu',
        devices='auto',
        callbacks=[checkpoint_balanced_acc, early_stop]
    )
    trainer.fit(model, datamodule=data_module)
    best_model_path = checkpoint_balanced_acc.best_model_path
    best_model = CNN_sequence.load_from_checkpoint(best_model_path, n_features=X.shape[1], n_classes=3, class_weights=class_weights)
    trainer.test(best_model, datamodule=data_module)


def CNN_sequence_fixed(sec=1):
    """
    CNN sequence classification with fixed-length windows.
    
    Trains and evaluates CNN model on fixed-length sequence data (1s, 2s, or 5s windows).
    Filters to target behaviors and excludes unknown classifications.
    
    Args:
        sec (int): Window length in seconds (default: 1)
    """
    input_path = f'/app/src/TEST/sequence_data_raw_original_{sec}s.csv'
    data = pd.read_csv(input_path)


    behavior_to_keep = ['Mount', 'Intromission', 'Ejaculation']
    #behavior_to_remove = ['base', 'Head away from female', 'Head to female', 'unknown']
    mask = data['behavior'].isin(behavior_to_keep)
    data = data[mask].reset_index(drop=True)

    mask = data['behavior'] != 'unknown'
    data = data[mask].reset_index(drop=True)

    print(data['behavior'].value_counts())

    X = data.drop(columns=['behavior'])
    y = data['behavior']

    print(y.value_counts())

    data_module = SequenceData(X, y, batch_size=32)
    data_module.setup('fit')

    class_weights = class_weights_calc(data_module, y)

    checkpoint_balanced_acc = ModelCheckpoint(
        monitor='val_balanced_accuracy',  # Average recall across all classes
        dirpath='checkpoints/',
        filename='cnn-{epoch:02d}-{val_balanced_accuracy:.3f}',
        save_top_k=1,
        mode='max'
    )

    early_stop = EarlyStopping(
        monitor='val_balanced_accuracy',
        patience=30,
        mode='max'
    )

    model = CNN_sequence_data(num_classes=3, class_weights=class_weights)
    trainer = pl.Trainer(
        max_epochs=1000,
        logger=TensorBoardLogger(save_dir='/app/src/TEST/logs_sequence_three_test_long_term_run/', name='test_classifier_sequence'),
        log_every_n_steps=1,
        accelerator='gpu',
        devices='auto',
        callbacks=[checkpoint_balanced_acc, early_stop]
    )
    trainer.fit(model, datamodule=data_module)
    best_model_path = checkpoint_balanced_acc.best_model_path
    best_model = CNN_sequence_data.load_from_checkpoint(best_model_path, num_classes=3, class_weights=class_weights)
    trainer.test(best_model, datamodule=data_module)


def CNN_predictive(data):
    """
    CNN-based predictive behavior modeling.
    
    Trains and evaluates a CNN model to predict future behavior from current
    signal features. Binary classification task predicting future behavior occurrence.
    
    Args:
        data (DataFrame): Processed data with features and future_behavior_encoded columns
    """
    X = data.drop(columns=['future_behavior'])
    y = data['future_behavior_encoded']
  
    data_module = CustomData_predictive(X, y, batch_size=32)
    data_module.setup('fit')

    class_weights = class_weights_predictive(data_module, y)

    checkpoint_balanced_acc = ModelCheckpoint(
        monitor='val_balanced_accuracy',
        dirpath='/app/src/TEST/logs_predictive_3s/',
        filename='cnn-{epoch:02d}-{val_balanced_accuracy:.3f}',
        save_top_k=1,
        mode='max'
    )

    early_stop = EarlyStopping(
        monitor='val_balanced_accuracy',
        patience=30,
        mode='max'
    )

    model = PredictiveData(num_classes=3, class_weights=class_weights)
    trainer = pl.Trainer(
        max_epochs=3000,
        logger=TensorBoardLogger(save_dir='/app/src/TEST/logs_predictive_3s/', name='test_classifier_sequence'),
        log_every_n_steps=1,
        accelerator='gpu',
        devices='auto',
        callbacks=[checkpoint_balanced_acc, early_stop]
    )

    trainer.fit(model, datamodule=data_module)
    best_model_path = checkpoint_balanced_acc.best_model_path
    best_model = PredictiveData.load_from_checkpoint(best_model_path, num_classes=3, class_weights=class_weights)
    trainer.test(best_model, datamodule=data_module)

    

if __name__ == "__main__":

    input_path = '/app/src/PREPROCESSING/UNPROCESSED_DATA/'
    output_path = '/app/src/PREPROCESSING/PROCESSED_DATA/'

    # LOAD ORIGININAL DATA WITH UTILS
    behavior_data = load_behavior(input_path)
    signal_data = load_signals(input_path)

    # PREPROCESSING METHODS IRLS AND MYMETHOD
    #IRLS_data = IRLS_preprocessing(signal_data, cor=True)
    #MYMETHOD_data = steps(signal_data)
    print("Signal data loaded.")

    # CNN SINGLE POINT WITHOUT OPTIMIZATION
    #filepath = f'/app/src/CLASSIFICATION/STUDY/oputna_study_cnn_single_point_original.pkl'
    #study = load_study(filepath)
    #cnn_single_point(behavior_data, signal_data, preprocessing='original', study=None)

    # CNN SINGLE POINT WITH OPTIMIZATION
    #cnn_single_point_with_optimization(behavior_data, signal_data, preprocessing='original', n_trials=50)

    #metrics(study)  
    #plot_study(study)

    #----------------------- Sequence based full classes ------------------------------
    
    # MLP SEQUENCE BASED WITHOUT OPTIMIZATION
    #cnn_sequence_based(behavior_data, signal_data, preprocessing='original', load=True)

    # RANDOM FOREST (counterintuitive load Fals loads the data set while True creates it, takes a long time to create)
    rf(behavior_data, signal_data, preprocessing='original', load=False)


    #----------------------- Sequence based fixed length (1s, 2s, and 5s) ------------------------------

    #data_new_sequence(behavior_data, signal_data, include_time=False, preprocessing='original')
    #check_feature_separation_sequence(preprocessing='original')
    #check_data_plot(signal_data)

    #----------------------- STATISTICAL ML ------------------------------
    #random_forest_sequence(preprocessing='original', sec=5)
    #svm_sequence(preprocessing='original', sec=5)
    #x_boost_sequence(preprocessing='original', sec=5)

    #----------------------- CNN ------------------------------
    CNN_sequence_fixed(sec=1)
    
    #--------------------------- PREDICTIVE TASK ---------------------------------------------

    #print("Start predictive task")
    #plot_transition_matrix()

    # ------ DATA CREATION ----
    X_train, X_val, X_test, y_train, y_val, y_test, data = create(behavior_data, signal_data, preprocessing='original', load=False)

    # ------ FEATURE SEPARATION ----
    #feature_separation_predictive(X_train, X_val, X_test, y_train, y_val, y_test)

    # ------ ML ----
    #random_forest_predictive(X_train, X_val, X_test, y_train, y_val, y_test)
    #svm_predictive(X_train, X_val, X_test, y_train, y_val, y_test)
    #xgboost_predictive(X_train, X_val, X_test, y_train, y_val, y_test)

    # ------ CNN ----
    CNN_predictive(data)

    exit()
