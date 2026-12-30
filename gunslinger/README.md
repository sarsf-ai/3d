# 노련한 총잡이

![원화 / 모델 / 옆 / 뒤](comparison.png)

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `gunslinger.glb/.fbx` | 8,690 (몸 7,738 + 권총 두 자루 952) | 4096, 1024 | 기본 |
| `gunslinger_outline.glb/.fbx` | 16,042 | 4096, 1024 | 검은 외곽선 포함 |
| `revolver.glb/.fbx` | 476 | 1024 | 권총 단품 |

키 182cm, 뼈대 21개(브리다와 같은 이름), 30fps. Unlit 재질로 쓰세요. GLB는 이미 Unlit이고 FBX는 엔진에서 바꿔야 합니다.

- 기본자세는 두 권총을 X자로 교차한 자세입니다. GLB는 열면 바로 이 자세이고, FBX는 바인드 포즈가 A포즈라서 `Idle`을 재생해야 합니다.
- 동작: `Idle`(기본자세), `Walk`, `Run`, `APose`
- 권총은 `Gunslinger_Revolvers` 메시로 나뉘어 있어 숨길 수 있습니다.

## 원화와의 일치

기본자세를 정면에서 전신 원화와 겹쳐 잰 값입니다 (`tools/compare.py`).

- 윤곽: 외곽선 버전 99.3%, 외곽선 없는 버전 96.1% (원화 외곽선 두께만큼 작습니다)
- 색: 평균 색차(dE) 3.2, 색차 10 이내인 픽셀 90%

옆과 뒤는 A포즈 시트에서 가져왔고 이 수치에 포함되지 않습니다.

## 다시 빌드

```sh
pip install -r ../brida/requirements.txt
python3 src/build.py            # 모델 생성
python3 tools/compare.py        # 원화와 비교
python3 tools/check_fbx.py      # FBX 확인
python3 tools/check_normals.py  # 면 방향 확인
python3 tools/viewer.py         # viewer.html 갱신
```
