$ErrorActionPreference = "Stop"

$cfg = "configs\default.yaml"

python src\train_effb0.py --config $cfg --pretrained
python src\train_custom_cnn.py --config $cfg
python src\train_specialist.py --config $cfg --pretrained
python src\train_mlp.py --config $cfg
python src\eval_ensemble.py --config $cfg
