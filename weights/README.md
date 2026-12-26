# 학습 완료 가중치

GitHub 커밋의 100MB 제한 때문에 [v1.0 Release](https://github.com/gxonu/Worldmodel-AI-Challenge/releases/tag/v1.0)에서 배포합니다.

| 파일 | 크기 | 역할 |
|---|---:|---|
| `v014_stride4_200k_soup.pt` | 465MB | **최종 추론 가중치** (Stage 2 체크포인트 4개 Model Soup) |
| `lidm2_best.pt` | 16MB | Latent IDM 행동 판독기 — Stage 2 보조 손실용 |

```bash
wget -P weights https://github.com/gxonu/Worldmodel-AI-Challenge/releases/download/v1.0/v014_stride4_200k_soup.pt
```

받은 뒤 `weights/v014_stride4_200k_soup.pt` 위치에 두면 `inference.py --weight-mode packaged`가 바로 동작합니다.
