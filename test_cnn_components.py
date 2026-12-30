import numpy as np
import torch

from src.models import Net, predict_net


def main():
    print("\n===== 1. CNN ARCHITECTURE =====")

    model = Net(n_labels=5)
    x = torch.randn(4, 12, 1000)
    output = model(x)

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    assert output.shape == (4, 5)
    assert torch.isfinite(output).all()
    print("CNN architecture: PASSED")

    print("\n===== 2. RHYTHM MODE =====")

    rhythm_model = Net(n_labels=12)
    rhythm_output = rhythm_model(torch.randn(4, 12, 1000))

    print("Rhythm output shape:", tuple(rhythm_output.shape))

    assert rhythm_output.shape == (4, 12)
    print("Rhythm architecture: PASSED")

    print("\n===== 3. PREDICT NET =====")

    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, index):
            x = torch.randn(12, 1000)
            y = torch.tensor([1, 0, 1, 0, 1], dtype=torch.float32)
            return x, y

    loader = torch.utils.data.DataLoader(
        DummyDataset(),
        batch_size=4,
        shuffle=False
    )

    device = torch.device("cpu")
    y_true, y_prob = predict_net(model, loader, device)

    print("y_true shape:", y_true.shape)
    print("y_prob shape:", y_prob.shape)
    print("Probability min:", y_prob.min())
    print("Probability max:", y_prob.max())

    assert y_true.shape == (8, 5)
    assert y_prob.shape == (8, 5)
    assert np.isfinite(y_prob).all()
    assert np.all((y_prob >= 0) & (y_prob <= 1))

    print("Predict net: PASSED")
    print("\nALL CNN COMPONENT TESTS PASSED")


if __name__ == "__main__":
    main()
