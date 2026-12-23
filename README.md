# Latent Emotional State Analysis from Football Videos

PyTorch research prototype for analysing the temporal evolution of facial-expression features in football videos. The output is a latent visual representation, not a psychological diagnosis.

## Research paper

Cường, T. H., Huy, N. Q., Sơn, T. H., Phương, T. T., Quân, N. M., & Giang, P. T. (2026). “Suy luận trạng thái cảm xúc tiềm ẩn dựa trên biểu cảm khuôn mặt cầu thủ bằng mô hình chuỗi thời gian tích hợp chất lượng ảnh.” *Tạp chí Khoa học Đại học Cần Thơ*, 62(5), 43–54. [DOI: 10.22144/ctujos.2026.215](https://doi.org/10.22144/ctujos.2026.215) · [Paper page](https://ctujsvn.ctu.edu.vn/index.php/ctujsvn/article/view/8798)

The paper uses face-image quality as a continuous reliability signal, LSTM for temporal modelling, and proposes LSI, TDI and LVI to describe latent-state dynamics.

## Pipeline

```text
Video -> RetinaFace -> FaceQnet -> Adaptive ResNet50 -> q_t * e_t -> LSTM -> LSI / TDI / LVI
```

![Project pipeline](demo/pineline.png)

## Demo

- [Sample output video](demo/result.mp4.mp4)
- [YouTube demo](https://youtu.be/hov_bqoBBvM)

## Project files

```text
main.py
src/data.py       # FER2013 and video feature windows
src/models.py     # Adaptive ResNet50 and LSTM
src/pipeline.py   # video preprocessing, quality fusion and latent metrics
src/train.py      # FER2013, sports fine-tuning and LSTM training
data/             # local datasets and processed video features
weights/          # local model checkpoints
tests/            # core tests
```

## Setup

Install a PyTorch/torchvision build matching your CPU or CUDA environment, then install project dependencies:

```bash
pip install -r requirements.txt
```

Datasets and model weights are not included. FER2013 expects a CSV with `pixels` and `emotion` columns. Sports images are organized in three class folders: `fatigue`, `stress`, and `excitement`.

## Run

Train the FER2013 model:

```bash
python main.py --stage train --task fer --input data/fer2013.csv --output weights/fer.pt
```

Fine-tune on sports face images:

```bash
python main.py --stage train --task sports --input data/sports_faces --checkpoint weights/fer.pt --output weights/sports.pt
```

Preprocess a video. Provide a TorchScript FaceQnet checkpoint and a trained feature checkpoint:

```bash
python main.py --stage preprocess --input data/raw/match.mp4 --checkpoint weights/fer.pt --faceqnet weights/faceqnet.torchscript --output data/processed/match.npz
```

Train the temporal model from extracted video records:

```bash
python main.py --stage train --task temporal --input data/processed --output weights/temporal.pt
```

Calculate metrics from an existing latent-state NumPy array shaped `[time, latent_dimension]`:

```bash
python main.py --stage analyze --input outputs/latent_states.npy --output outputs/metrics.npz
```

## Notes

- Quality is applied as `x_t = q_t * e_t`; low-quality and missing detections remain in the sampled timeline with reduced or zero contribution.
- LSI, TDI and LVI describe model representations; they do not verify a player's psychological state.
- The current CLI does not yet generate latent-state arrays from video or render metric plots. The `evaluate` stage currently follows the latent-metric path.
- The paper's reported results have not been reproduced by this repository. Runtime tests require PyTorch and have not been run in the current environment.
