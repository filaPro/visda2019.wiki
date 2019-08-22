*Date*: 22.08, *Commit*: 0c1b38e, *Accuracy*: 4.61114e-01, *Comment*: Source model, EfficientNetB5, Dropout: .2, 2 x Dense
<details><summary>code</summary>

```python
import os
import tensorflow as tf
from functools import partial

from trainer import Trainer
from tester import Tester
from models import SourceTrainStep, SourceTestStep, build_backbone
from utils import (
    DOMAINS, N_CLASSES, make_dataset, make_domain_dataset, get_time_string, copy_runner
)
from preprocessor import Preprocessor

DATA_PATH = '/group-volume/orc_srr/d.rukhovich/tfrecords_links'
LOG_PATH = f'/group-volume/orc_srr/d.rukhovich/logs/{get_time_string()}-source'
BATCH_SIZE = 96
IMAGE_SIZE = 224
N_PROCESSES = 16
BACKBONE_NAME = 'efficient_net_b5'
CONFIG = [
    {'method': 'keras', 'mode': 'torch'},
    {'method': 'resize', 'height': IMAGE_SIZE, 'width': IMAGE_SIZE}
]


def build_top(n_classes):
    return tf.keras.Sequential([
        tf.keras.layers.GlobalAveragePooling2D(input_shape=(7, 7, 2048)),
        tf.keras.layers.Dense(2048, activation='relu'),
        tf.keras.layers.Dropout(.2),
        tf.keras.layers.Dense(2048, activation='relu'),
        tf.keras.layers.Dropout(.2),
        tf.keras.layers.Dense(n_classes, activation='softmax')
    ])


build_top_lambda = partial(build_top, n_classes=N_CLASSES)
build_backbone_lambda = partial(build_backbone, name=BACKBONE_NAME, size=IMAGE_SIZE)
preprocessor = Preprocessor(CONFIG)

train_dataset = make_dataset(
    source_path=os.path.join(DATA_PATH, 'source', 'all'),
    source_preprocessor=preprocessor,
    target_path=os.path.join(DATA_PATH, 'target', 'all'),
    target_preprocessor=preprocessor,
    domains=DOMAINS,
    batch_size=BATCH_SIZE,
    n_processes=N_PROCESSES
)

copy_runner(__file__, LOG_PATH)
build_train_step_lambda = partial(
    SourceTrainStep,
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda,
    domains=DOMAINS,
    freeze_backbone_flag=True,
    backbone_training_flag=False,
    learning_rate=.001,
    batch_size=BATCH_SIZE
)
Trainer(
    build_train_step_lambda=build_train_step_lambda,
    n_epochs=1,
    n_train_iterations=100,
    log_path=LOG_PATH,
    restore_model_flag=False,
    restore_optimizer_flag=False,
    single_gpu_flag=False
)(train_dataset)

build_train_step_lambda = partial(
    SourceTrainStep,
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda,
    domains=DOMAINS,
    freeze_backbone_flag=False,
    backbone_training_flag=False,
    learning_rate=.0001,
    batch_size=BATCH_SIZE
)
Trainer(
    build_train_step_lambda=build_train_step_lambda,
    n_epochs=3,
    n_train_iterations=1000,
    log_path=LOG_PATH,
    restore_model_flag=True,
    restore_optimizer_flag=False,
    single_gpu_flag=False
)(train_dataset)

build_train_step_lambda = partial(
    SourceTrainStep,
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda,
    domains=DOMAINS,
    freeze_backbone_flag=False,
    backbone_training_flag=False,
    learning_rate=.00001,
    batch_size=BATCH_SIZE
)
Trainer(
    build_train_step_lambda=build_train_step_lambda,
    n_epochs=3,
    n_train_iterations=1000,
    log_path=LOG_PATH,
    restore_model_flag=True,
    restore_optimizer_flag=False,
    single_gpu_flag=False
)(train_dataset)

test_dataset = make_domain_dataset(
    path=os.path.join(DATA_PATH, 'target', 'all'),
    preprocessor=preprocessor,
    n_processes=N_PROCESSES
).batch(BATCH_SIZE)
build_test_step_lambda = partial(
    SourceTestStep,
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda
)
Tester(build_test_step_lambda=build_test_step_lambda, log_path=LOG_PATH)(test_dataset)

```
</details>

*Date*: 14.08, *Commit*: d522eb8, *Accuracy*: 4.45841e-01, *Comment*: Source model, EfficientNetB5, Dropout: .2
<details><summary>code</summary>

```python
import tensorflow as tf
from functools import partial

from trainer import Trainer
from tester import Tester
from models import SourceTrainStep, SourceTestStep, build_backbone
from utils import DOMAINS, N_CLASSES, read_paths_and_labels, make_dataset, make_domain_dataset
from preprocessor import Preprocessor

RAW_DATA_PATH = '/content/data/raw'
LOG_PATH = '/content/data/logs'
BATCH_SIZE = 4
IMAGE_SIZE = 224
BACKBONE_NAME = 'efficient_net_b5'
CONFIG = [
    {'method': 'keras', 'mode': 'torch'},
    {'method': 'resize', 'height': IMAGE_SIZE, 'width': IMAGE_SIZE}
]


def build_top(n_classes):
    return tf.keras.Sequential([
        tf.keras.layers.GlobalAveragePooling2D(input_shape=(7, 7, 2048)),
        tf.keras.layers.Dense(4096, activation='relu'),
        tf.keras.layers.Dropout(.2),
        tf.keras.layers.Dense(n_classes, input_shape=(4096,), activation='softmax')
    ])


build_top_lambda = partial(build_top, n_classes=N_CLASSES)
build_backbone_lambda = partial(build_backbone, name=BACKBONE_NAME, size=IMAGE_SIZE)

paths_and_labels = read_paths_and_labels(RAW_DATA_PATH, DOMAINS)
target_paths = paths_and_labels['target']['train']['paths'] + paths_and_labels['target']['test']['paths']
target_labels = paths_and_labels['target']['train']['labels'] + paths_and_labels['target']['test']['labels']
train_dataset = iter(make_dataset(
    source_paths=paths_and_labels['source']['train']['paths'],
    source_labels=paths_and_labels['source']['train']['labels'],
    source_config=CONFIG,
    target_paths=target_paths,
    target_labels=target_labels,
    target_config=CONFIG,
    batch_size=BATCH_SIZE
))
validate_dataset = iter(make_dataset(
    source_paths=paths_and_labels['source']['test']['paths'],
    source_labels=paths_and_labels['source']['test']['labels'],
    source_config=CONFIG,
    target_paths=target_paths,
    target_labels=target_labels,
    target_config=CONFIG,
    batch_size=BATCH_SIZE
))

train_step = SourceTrainStep(
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda,
    domains=DOMAINS,
    freeze_backbone_flag=True,
    backbone_training_flag=False,
    learning_rate=0.001
)
trainer = Trainer(
    train_step=train_step,
    n_iterations=1000,
    n_log_iterations=100,
    n_save_iterations=1000,
    n_validate_iterations=0,
    log_path=LOG_PATH,
    restore_model_flag=False,
    restore_optimizer_flag=False
)
trainer(validate_dataset, train_dataset)

train_step = SourceTrainStep(
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda,
    domains=DOMAINS,
    freeze_backbone_flag=False,
    backbone_training_flag=False,
    learning_rate=0.0001
)
trainer = Trainer(
    train_step=train_step,
    n_iterations=10000,
    n_log_iterations=100,
    n_save_iterations=10000,
    n_validate_iterations=0,
    log_path=LOG_PATH,
    restore_model_flag=True,
    restore_optimizer_flag=False
)
trainer(train_dataset, validate_dataset)

train_step = SourceTrainStep(
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda,
    domains=DOMAINS,
    freeze_backbone_flag=False,
    backbone_training_flag=False,
    learning_rate=0.00001
)
trainer = Trainer(
    train_step=train_step,
    n_iterations=5000,
    n_log_iterations=100,
    n_save_iterations=5000,
    n_validate_iterations=0,
    log_path=LOG_PATH,
    restore_model_flag=True,
    restore_optimizer_flag=False
)
trainer(train_dataset, validate_dataset)

test_dataset = iter(make_domain_dataset(
    paths=target_paths,
    labels=target_labels,
    preprocessor=Preprocessor(CONFIG),
    batch_size=BATCH_SIZE,
    seed=None
))
test_step = SourceTestStep(
    build_backbone_lambda=build_backbone_lambda,
    build_top_lambda=build_top_lambda
)
tester = Tester(test_step=test_step, log_path=LOG_PATH)
tester(test_dataset)


```
</details>

*Date*: 11.08, *Commit*: 5fcdbfe, *Accuracy*: 4.30427e-01, *Comment*: Source model, EfficientNetB5
<details><summary>code</summary>

```python
import tensorflow as tf
from functools import partial

from trainer import Trainer
from tester import Tester
from models import SourceTrainStep, SourceTestStep, get_backbone
from utils import DOMAINS, N_CLASSES, read_paths_and_labels, make_dataset, make_domain_dataset
from preprocessor import Preprocessor

RAW_DATA_PATH = '/content/data/raw'
LOG_PATH = '/content/data/logs'
BATCH_SIZE = 4
IMAGE_SIZE = 224
BACKBONE_NAME = 'efficient_net_b5'
CONFIG = [
    {'method': 'keras', 'mode': 'torch'},
    {'method': 'resize', 'height': IMAGE_SIZE, 'width': IMAGE_SIZE}
]


def build_model(image_size, n_classes, name):
    return tf.keras.Sequential([
        get_backbone(name)(
            input_shape=(image_size, image_size, 3),
            include_top=False,
            weights='imagenet'
        ),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(4096, activation='relu'),
        tf.keras.layers.Dense(n_classes, input_shape=(4096,), activation='softmax')
    ])


build_model_lambda = partial(build_model, image_size=IMAGE_SIZE, n_classes=N_CLASSES, name=BACKBONE_NAME)

paths_and_labels = read_paths_and_labels(RAW_DATA_PATH, DOMAINS)
target_paths = paths_and_labels['target']['train']['paths'] + paths_and_labels['target']['test']['paths']
target_labels = paths_and_labels['target']['train']['labels'] + paths_and_labels['target']['test']['labels']
train_dataset = iter(make_dataset(
    source_paths=paths_and_labels['source']['train']['paths'],
    source_labels=paths_and_labels['source']['train']['labels'],
    source_config=CONFIG,
    target_paths=target_paths,
    target_labels=target_labels,
    target_config=CONFIG,
    batch_size=BATCH_SIZE
))
validate_dataset = iter(make_dataset(
    source_paths=paths_and_labels['source']['test']['paths'],
    source_labels=paths_and_labels['source']['test']['labels'],
    source_config=CONFIG,
    target_paths=target_paths,
    target_labels=target_labels,
    target_config=CONFIG,
    batch_size=BATCH_SIZE
))

train_step = SourceTrainStep(
    build_model_lambda=build_model_lambda,
    domains=DOMAINS,
    n_frozen_layers=569,
    learning_rate=0.001
)
trainer = Trainer(
    train_step=train_step,
    n_iterations=100,
    n_log_iterations=100,
    n_save_iterations=100,
    n_validate_iterations=10,
    log_path=LOG_PATH,
    restore_model_flag=False,
    restore_optimizer_flag=False
)
trainer(validate_dataset, train_dataset)

train_step = SourceTrainStep(
    build_model_lambda=build_model_lambda,
    domains=DOMAINS,
    n_frozen_layers=0,
    learning_rate=0.0001
)
trainer = Trainer(
    train_step=train_step,
    n_iterations=10000,
    n_log_iterations=100,
    n_save_iterations=10000,
    n_validate_iterations=0,
    log_path=LOG_PATH,
    restore_model_flag=True,
    restore_optimizer_flag=False
)
trainer(train_dataset, validate_dataset)

train_step = SourceTrainStep(
    build_model_lambda=build_model_lambda,
    domains=DOMAINS,
    n_frozen_layers=0,
    learning_rate=0.00001
)
trainer = Trainer(
    train_step=train_step,
    n_iterations=5000,
    n_log_iterations=100,
    n_save_iterations=5000,
    n_validate_iterations=0,
    log_path=LOG_PATH,
    restore_model_flag=True,
    restore_optimizer_flag=False
)
trainer(train_dataset, validate_dataset)

test_dataset = iter(make_domain_dataset(
    paths=target_paths,
    labels=target_labels,
    preprocessor=Preprocessor(CONFIG),
    batch_size=BATCH_SIZE
))
test_step = SourceTestStep(build_model_lambda, domains=DOMAINS)
tester = Tester(test_step=test_step, log_path=LOG_PATH)
tester(test_dataset)

```
</details>