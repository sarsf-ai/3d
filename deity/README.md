# 비대칭 사슴뼈 야수신

| 파일 | 트라이 수 | 텍스처 | 용도 |
|---|---|---|---|
| `deity.glb/.fbx` | 5,642 | 2048 | 기본 |
| `deity_outline.glb/.fbx` | 11,248 | 2048 | 검은 외곽선 포함 |
| `deity_280tris.glb/.fbx` | 293 | 32×32, 플랫, 디더링 없음 | 시트의 초저폴리 사양 |
| `staff.glb/.fbx` | 561 | 512 | 신성한 뿔 지팡이 (1.94m) |

키 220cm(두개골 꼭대기 기준 8등신), 뿔과 후광까지 268cm. 뼈대 23개(브리다와 같은 이름), 동작 `Idle` / `Walk` / `Run` (30fps). Unlit 재질로 쓰세요.

- 뒤쪽 망토는 만들지 않았습니다.
- 시트의 옆모습과 뒷모습에는 양쪽 다리가 모두 짐승 다리로 그려져 있습니다. 정면을 따라 오른쪽은 샌들을 신은 사람 다리로 만들었고, 그 옆과 뒤 텍스처는 새로 그렸습니다.
- 후광은 옆모습에 없어서, 깊이를 이전 대칭 시트에서 가져왔습니다. 짐승 쪽 옆모습(`ref/sideL.png`)도 그 시트입니다.

```sh
pip install -r ../brida/requirements.txt
python3 src/build.py          # 모델 생성
python3 tools/check.py        # 원화와 윤곽 비교
python3 tools/check_fbx.py    # FBX 확인
python3 tools/viewer.py       # viewer.html 갱신
```
