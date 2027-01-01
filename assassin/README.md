# 공허의 암살자

![원화와 하이폴리 비교](comparison_high.png)

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `assassin_high_outline.glb/.fbx` | 277,708 | 4096 | 하이폴리, 검은 외곽선 포함 |
| `assassin_high.glb/.fbx` | 220,080 | 4096 | 하이폴리 |
| `assassin_outline.glb/.fbx` | 8,346 | 2048 | 검은 외곽선 포함 |
| `assassin.glb/.fbx` | 4,386 | 2048 | 기본 |
| `assassin_270tris.glb/.fbx` | 274 | 32×32, 플랫, 디더링 없음 | 시트의 초저폴리 사양 |
| `shamshir`, `jambiya`, `throwing_dagger` | 144, 100, 108 | 256×512 | 손에 쥐는 무기 (원점 = 손잡이) |

키 178cm, 애니메이션 없음. Unlit 재질로 쓰세요. `assassin.blend`에 전부 들어 있습니다.

## 하이폴리

- 로우폴리를 곡면으로 세분화하고, 윤곽을 원화에 다시 맞추고, 천 두께와 주름을 실제 입체로 넣은 모델입니다. 뼈대는 로우폴리와 같습니다.
- 텍스처는 시트를 Real-ESRGAN으로 8배 키운 그림(`ref/art_8x.webp`)에서 구웠습니다. 4096 원본은 `textures/assassin_high_4096.png`입니다.
- GLB는 Unlit, FBX는 조명을 받는 재질입니다.

## 뼈대

- 몸: 기본 이름은 브리다와 같습니다. 손은 `Fingers`, `Thumb`로 나뉩니다.
- 망토: `Cape1` → `Cape2` → `Cape3`
- 코트 자락: `Left/RightCoatFront`, `Left/RightCoatBack`. 허벅지를 따라 움직이고, 따로 돌릴 수도 있습니다.
- 손목 칼날은 `LeftLowerArm`에, 허리의 칼과 주머니는 `Hips`에 붙어 있습니다.

## 다시 만들기

```sh
pip install -r ../brida/requirements.txt
python3 src/build.py            # 모델 생성
python3 src/high.py             # 하이폴리까지 생성 (약 1분)
python3 tools/check.py          # 원화와 윤곽 비교
python3 tools/check_normals.py  # 면 방향 확인
python3 tools/check_fbx.py      # FBX 확인
python3 tools/viewer.py         # viewer.html 갱신 (관절 확인용 자세는 뷰어에만 있음)
```
