OUTPUT=$1
MAX_LEN=$2
MAX_STEPS=$3
POOL_SZ=$4
PRIMAL_FUNC=$5

if [ "$OUTPUT" == "" ]; then
    OUTPUT="output/debug"
fi

if [ "$MAX_LEN" == "" ]; then
    MAX_LEN=8192
fi

if [ "$MAX_STEPS" == "" ]; then
    MAX_STEPS=1000
fi

if [ "$POOL_SZ" == "" ]; then
    POOL_SZ=16
fi

if [ "$PRIMAL_FUNC" == "" ]; then
    POOL_FUNC="topk"
fi

mkdir -p $OUTPUT
echo "OUTPUT=$OUTPUT"
echo "MAX_LEN=$MAX_LEN"
echo "MAX_STEPS=$MAX_STEPS"
echo "POOL_SZ=$POOL_SZ"
echo "PRIMAL_FUNC=$PRIMAL_FUNC"

mkdir -p $OUTPUT

deepspeed --num_nodes 1 --hostfile ds_configs/hostfile --master_port=29501 --master_addr=10.232.235.147 fine-tune.py  \
        --model_name_or_path /chenyaofo/hf_models/Llama-2-7b-hf/ \
		--rope_theta 5e5 \
        --bf16 True \
        --output_dir $OUTPUT \
		--logging_dir $OUTPUT \
        --data_dir /chenyaofo/datasets/slimpajama-per-source-length-upsample \
        --model_max_length $MAX_LEN \
        --replace True \
		--pool_size $POOL_SZ \
		--primal_ratio 0.1 \
        --primal_func $PRIMAL_FUNC \
		--log_scale False \
        --num_train_epochs 1  \
        --per_device_train_batch_size 1     \
        --per_device_eval_batch_size 1     \
        --gradient_accumulation_steps 8     \
        --evaluation_strategy "steps"     \
		--eval_steps 10000 \
        --save_strategy "steps"     \
        --save_steps 250     \
        --save_total_limit 10     \
        --learning_rate 2e-5     \
        --weight_decay 0.0     \
        --warmup_steps 20     \
        --lr_scheduler_type "constant_with_warmup"     \
        --logging_steps 1     \
		--log_level "debug" \
        --deepspeed "ds_configs/stage2.json" \
        --tf32 True \
        --max_steps $MAX_STEPS 2>&1 | tee $OUTPUT/training.log