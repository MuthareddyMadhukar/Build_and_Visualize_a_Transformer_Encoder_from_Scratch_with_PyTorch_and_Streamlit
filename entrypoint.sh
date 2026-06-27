#!/bin/sh

# If verification files don't exist, generate them
if [ ! -f "verification/attention_output.json" ] || [ ! -f "verification/encodings_output.json" ]; then
    echo "Verification files not found. Running shape verification..."
    python verify_shapes.py
fi

# If trained model or metrics don't exist, run training
if [ ! -f "models/final_model.pth" ] || [ ! -f "logs/training_metrics.csv" ]; then
    echo "Trained model or metrics not found. Running training..."
    python train.py
fi

# Start Streamlit
echo "Starting Streamlit dashboard..."
exec streamlit run app.py --server.port=8501 --server.address=0.0.0.0
