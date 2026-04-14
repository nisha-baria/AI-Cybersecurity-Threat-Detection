def detect_threat(model, sample):
    predictions = model.predict(sample)

    for i, pred in enumerate(predictions):
        if pred != "BENIGN":
            print(f"⚠️ Threat detected in sample {i}: {pred}")
        else:
            print(f"✅ Normal traffic in sample {i}")