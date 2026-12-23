# AnimCV — Agentic Animation Authoring 전환 계획

**상태:** 2026-12-23 사용자 합의에 따른 제품·Architecture 방향 및 개발 우선순위. 구현 승인/새 Batch 지시문/Production 채택 판정이 아니다.  
**기준:** `Dual_Stage_Generator`, W159 및 해당 Worklog §12의 사용자 정성 검토까지.  
**상위 계약:** [PRODUCT_VISION.md](../PRODUCT_VISION.md) §4.2. 현행 기술 계약·기존 Worklog의 판정은 보존한다.

## 1. 목표와 전환 이유

AnimCV를 단방향 Video-to-Animation Converter에서 **사용자와 AI가 반복적으로 Animation을 제작·수정하는 Agentic Animation Authoring System**으로 발전시킨다. 영상은 필수가 아닌 Reference 중 하나다. 사용자는 Blender Animation Tab과 같은 DCC 상호작용을 통해 Bone/Keyframe/구간을 직접 수정·선택하고, 자연어로 의미·변경 범위·보존 대상을 지시할 수 있어야 한다.

예: 사용자가 특정 프레임에서 Spine을 펴고 “이 자세를 기준으로 보행 구간 전체에서 허리를 펴줘. 기존 보폭과 팔 움직임은 유지해”라고 요청한다. 시스템은 수정한 Rig의 자세와 영상, 기존 Motion, 시간 범위 및 제약을 함께 이해하고 Animation 후보를 재구성한다. 결과물은 실제 Rig에서 검증하며 사용자에게 영향 범위를 보여주고 수락·거절·되돌리기를 허용한다.

이 목표는 종전 제품 비전(복원·편집·Style Transfer·Synthesis)을 폐기하지 않고 구체화한다. Pose 정확도는 중요한 하위 지표지만 최종 성공 기준은 **동작의 충실도와 의도, Rig 적합성, 실제 Animation 품질 및 편집 가능성**이다. 정밀한 GT 매칭만을 위해 자연스러운 동작·사용자 의도를 포기하지 않는다.

## 2. 전환을 뒷받침하는 증거와 한계

| 증거 | 검증된 범위 | 남은 문제 |
| --- | --- | --- |
| [W149–W151 HMR-native](HMR_NATIVE_PATH_STATUS_AND_CONTRACT.md) | Native state→BaseRig의 opt-in rotation transfer와 chain-aware spine 후보; W151 pelvis→neck transfer median 17.2°→1.5° | 특정 mapping/profile과 방향 fidelity의 검증이지 Rig-independent Motion이나 body-relative 관계 보존의 검증은 아니다. |
| [W154](154_WORKLOG_TARGETED_VLM_MOTION_QA_FINETUNE.md), [W155](155_WORKLOG_LATENT_SEMANTIC_DECODING.md) | Qwen3-VL latent에서 정적 3D 관계 일부 readout 가능 | Native QA LoRA의 변화 방향·두 번째 이미지 의존성 부족; frozen latent decoding에서도 temporal change/grounding과 LoRA utility는 미입증. |
| [W157](157_WORKLOG_ERROR_RICH_TEMPORAL_EVIDENCE.md) | 실제 HMR 오류의 관측 가능성 분류 | 관측 가능한 인접 프레임의 관계를 그대로 차용하는 oracle은 대부분의 오류 유형에 충분치 않았다. Learned reader는 실행되지 않았다. |
| [W158](158_WORKLOG_CONDITIONAL_MOTION_COMPLETION.md) | 3DPW TEST의 HMR 2.0b 오류에 대해 17-joint root-relative motion-only Transformer B가 MPJPE −5.69 mm, limb direction −2.14°; 오류 보정 utility | Frozen vision/VLM feature 추가의 TEST 이득 미입증(C−B +0.29 mm, D−B +0.02 mm). B는 WHAM에서 악화(+9.26 mm), 3DHP에서 유의미한 개선 미입증. 적은 관절의 위치·보정 학습이며 범용 Motion Semantics/Generation의 증거가 아니다. |
| [W159](159_WORKLOG_RIGGED_ANIMATION_READINESS.md) | BaseRig_Skinned.fbx와 고정 길이·Skinning·editable Action, W158-B limb direction improvement transfer; 사용자 눈에 일부 하체 자세 개선 | 방향 보존은 계약상 성립한다. 사용자 검토는 손이 코/가방끈 가까이 가지 않는 등 동작 관계 불일치 때문에 결과를 완성 Animation으로 거부했다. W159 §12의 GT transfer에서도 wrist→head 거리 변화 p95 약 6–15 cm(leg length 정규화 7–18%). 표면 접촉은 미측정. |
| W159 export / sequence | 키 단순화 off에서 Blender readback ≤4 µm(리뷰 세트) | 기존 exporter Stage 0 FAIL(1 mm 기준), 리뷰 세트 최대 vertex drift 36.4 mm; 기본 경로 채택 아님. A/B/D 6 fps key+보간, WHAM native 30 fps·부분 track coverage. Camera-relative lean과 world/gravity, Root Translation·접지·환경 접촉 미검증. |

위 수치는 해당 Worklog(3DPW 등 명시된 평가 모집단, Agent-run)의 기록이다. 독립 재실행/새 수치/판정 변경이 아니다. W159 §12의 측정은 사후 기술적 진단, limb direction verdict와 별개이다. W159의 성공 부분을 유지하되 전체 Animation Readiness 및 임의 Rig 일반화에 성공했다고 주장하지 않는다.

핵심 문제는 두 가지다.

1. **Source skeleton 종속성:** Rest pose·관절계층·Bone 길이와 비율·축·spine 분할이 달라지면 동일한 Rotation/segment direction만 전송해도 end-effector와 신체의 관계가 달라진다. Camera/root orientation 및 upstream estimation 오류는 별도 원인이므로 맹목적으로 Retargeting에 귀속하지 않는다.
2. **행동 의미의 소실:** 관절의 기하학적 상태가 복원돼도 손-신체/물체 관계, 지지발, 몸의 상승, 이동 방향·타이밍·동작 의도가 보존되지 않을 수 있다. Pose의 자연스러움과 Reference fidelity, 스타일/의도적 변화는 별개 평가 축이다.

## 3. 목표 Architecture (directional, 인터페이스 가설)

```text
 Source Video / Motion Reference      Text / Conversation / Manual Rig Edit
        |                              |
        v                              v
 Geometry observation &                Multimodal Semantic Model
 3D hypothesis (HMR, WHAM, ...) ------> (video + text + motion/edit context)
        |                              |                |
        |                              |                +--> Language head
        |                              v                     (dialogue / intent)
        +----------------> Motion-grounded semantic conditioning
                                      |
 Editable motion state + hard user constraints + uncertainty
                    <-----------> Conditional Motion Decoder
                                      |
     Target Rig Profile ------------> Rig-aware Motion Realization
                                      | (FK/IK/constraints as appropriate)
                                      v
                          Actual Rig / Mesh evaluation
                                      |
                           Preview / editable Action
                                      |
                     Accept / reject / revise / undo
                                      |
                        Versioned animation state
```

이것은 한 방향의 데이터 변환만이 아니라 편집 상태에 대한 반복적인 제안·검증·수정 흐름이다. 각 블록은 책임 경계이며 별도 모델·라이브러리·새 파일을 무조건 요구하지 않는다.

### 3.1 Semantic Intelligence의 통합

- 목표는 영상과 자연어를 Motion에 Grounding할 수 있는 **공유 Multimodal Semantic Backbone**이다. 사용자의 Prompt를 이해하는 Agent와 Motion Reconstruction/Editing의 의미 해석 모델을 서로 독립적인 두 지능으로 반드시 분리하지 않는다. 같은 Backbone에서 Language head와 Motion conditioning/readout 경로를 활용하는 것이 우선 설계 가설이다.
- Motion Decoder는 필요한 경우 모델의 token/latent를 직접 활용한다. 자연어 round trip을 강제하지 않는다. 영상 고유의 시공간·style 세부 정보와 자연어의 불완전한 명세를 억지로 동일한 단일 Vector에 압축하지 않는다. 의미 정렬, 편집 조건, 실제 Motion State를 구분한다.
- 기존 HMR/WHAM은 기하학적 관측과 source-native pose 제공자로 유지 가능하다. W158은 frozen 비교군/보정 후보이며 범용 생성기로 간주하지 않는다. Qwen3-VL은 후보; pretrained VLM의 Motion 능력은 가정하지 않는다.
- Frozen probing → 실제 Motion readout/conditioning utility → 필요한 Fine-tuning 순으로 부족한 능력을 귀속한다. Fine-tuning으로 부족할 때 Motion/Geometry encoder, temporal encoder, projector 또는 별도 구조 추가를 평가할 수 있다. 영상·텍스트·motion paired supervision, 편집 전후/지시/보존 제약 데이터 등 필요한 대응 데이터는 실제 확보·품질·분리를 먼저 검증한다. 정확한 모델 구조, 학습 objective, latent dimension은 미결정이다.
- 서로 다른 Visual/Text encoder를 붙이는 기술적 선택 자체는 배제하지 않는다. 별도의 일반 Agent가 자연어로 모든 움직임을 지시하는 구조를 기본 정책으로 고정하지 않으며, 수치적 trajectory와 Rig realization은 Language head가 직접 arbitrary quaternion을 작성하는 문제로 환원하지 않는다.

### 3.2 Motion state와 Rig realization

- Rig-independent는 임의의 Skeleton에 동일 Rotation을 보내는 뜻이 아니다. Source의 해부학/비율/관측 원본을 보존하고, transferable한 body-relative relation, semantic landmark/chain, 시간 관계, 가능한 root/world trajectory 및 contact/interaction을 명시적으로 표현하는 방향이다. 구체적 representation은 실제 편집 사례로 입증하며 MotionGraph/Human Motion State를 무조건 대체하지 않는다.
- Rig Profile은 Hierarchy, Rest/Bind Transform, 축·길이·비율, mapping/chain과 가동 범위/지원 범위를 제공한다. Target Mesh의 실제 Skinning을 적극 활용하고, 가능한 경우 semantic surface anchor를 고려한다. 고정 Bone length/rest/weights를 변경하여 겉보기 정확도를 얻지 않는다.
- Rig-aware realization은 동작에 중요한 end-effector/body-relative relation, 지지·방향·시간적 연속성 및 사용자 제약을 대상 Rig의 feasible motion으로 실현한다. Reachability와 상충 제약을 확인하며 불가능한 관계를 조용히 성공 처리하지 않는다. Surface contact는 landmark proximity만으로 확정하지 않는다.
- Camera-relative와 source/body/world 좌표계, Root Orientation과 Translation, real timestamp 및 FPS를 분리한다. 보이지 않는 세계 좌표/접점은 UNKNOWN 또는 가설로 관리한다. 추론 시 평가 GT·정답 contact를 읽어서는 안 된다. Oracle은 Rig realization 자체의 독립 검증 통제군으로만 사용한다.

### 3.3 편집 상태와 사용자 통제

- 원본 Reference, 관측·추정·불확실성, Motion proposal, 승인된 Rig Action 및 변경 이력을 분리한다. Latent는 유일한 authoritative state가 아니다.
- Manual Bone edit 및 Keyframe 선택은 Multimodal Input이다. Target Rig identity, bone/semantic region, 시간 범위, 좌표계, 사용자 lock, before/after를 잃지 않고 조건/제약으로 전달한다. Raw pose를 해석하면서 입력 자체를 silently 변경하지 않는다.
- “수정할 것 / 유지할 것”, 사용자 hard constraint / learned soft prior / observed evidence를 구분한다. 충돌 시 불확실성·제약 불가능성과 영향 범위를 표시한다. 사용자의 의도적 stylization과 Reference Reconstruction 실패를 구분한다.
- 기존 editable Action, proposal/accept/reject/revert, WORLD_POSITION_PIN 및 transaction 실험의 검증된 계약을 활용한다. 자동으로 새로운 Editor/DB/transaction system을 재작성하지 않는다. Actual Rig/Mesh readback, preview 및 사용자 수락 후 commit, undo 가능한 변경이 목표다.

## 4. 개발 우선순위 (사용자 합의)

**Architecture는 Agentic Authoring을 기준으로 설계하고, Implementation은 Rig-aware Motion realization부터 확보한다.** 이는 기존 단방향 Converter 완성에 매몰되자는 뜻이 아니다. 후속 Semantic/Decoder의 효용을 검증할 수 있는 최소 신뢰 기반을 먼저 마련한다.

| 단계 | 중심 질문 / 필요한 증거 | 보류 범위 |
| --- | --- | --- |
| 1. Rig-independent Motion & Rig-aware realization (우선) | 정상 Motion을 다른 비율·계층의 Rig에 적용해 의미 있는 body-relative/end-effector 관계와 전체 자세를 유지할 수 있는가? 동일 입력/기존 rotation-only 비교, oracle/real reconstruction 분리, 실제 BaseRig skin과 구조가 다른 복수 Rig 및 실제 영상 사례의 평가. | 모든 임의 Rig 지원, 완전한 world/contact reconstruction, 전체 Agent/신규 DCC 구축을 선행조건으로 삼지 않는다. 영상으로 관측 불가한 contact/root를 입증한 것으로 취급하지 않는다. |
| 2. Multimodal Motion Understanding | 영상·자연어의 동작 의미가 실제 motion latent/decoder에 Grounding되고 반사실 입력 변화에도 대응하는가? Vision-only/motion-only/text condition 등 대조군과 실제 trajectory/rig output으로 확인. | QA accuracy/latent probe만으로 성공 선언하지 않는다. 미승인 Full Training·backbone 교체 금지. |
| 3. Conditional Motion Editing | 동일 existing Motion에서 다른 Prompt/Keyframe edit가 의도한 변화를 일으키는가? 수정 범위, 보존 조건, 전체 시간 일관성, 직접 편집+자연어 조합, 실제 target Rig 검증. | 단순 smoothing, 전체 재생성이나 unrelated change로 편집 성공 주장하지 않는다. |
| 4. Interactive Agentic System | 영상 또는 기존 애니메이션으로 시작해 반복적인 자연어/직접 편집, prompt+Bone edit, preview, 승인·거절·undo, export가 실제 사용자 작업에서 유용한가? | 초기 간단한 Preview/상호작용 검증은 앞 단계에서도 허용하되 범용 Production UI/통합은 별도 승인. |

단계 번호는 Architecture 판단의 우선순위이며 고정 Batch 번호 또는 모두 완결 후에만 다음 작업을 하는 폭포수 일정이 아니다. 작은 end-to-end edit prototype으로 가설을 검증할 수 있다. Stage 1을 완벽하게 만들어야 Stage 2로 갈 수 있다는 조건은 없다. 사용자 승인과 유효한 증거에 따라 단계 내 검증 범위를 정한다. Root Motion/Camera/Contact, occlusion completion, style transfer, interchange는 없애지 않으며 필요할 때 해당 단계에 편입한다.

## 5. 검증 및 투자 원칙

- Source→observations→geometry/learned representation→motion decision→target Rig→skin/animation artifact→사용자 작업 효용을 구분한다. 보정 효과가 prior에만 있는지 semantic condition에 인과적으로 의존하는지, upstream과 transfer 중 어디서 오류가 생겼는지 별도 검증한다.
- Baseline을 고정해 통제된 synthetic/known motion, real-video replay, held-out motion/source/rig, paired qualitative review로 비교한다. 의미 있는 개선을 최종 Animation에서 확인한다. Frame rate/coverage, camera alignment, source identity, anatomical reachability, rig mapping, bone length·rest identity, contact/trajectory/timing, temporal behavior, deformation, export/re-import 를 필요한 범위에서 계정한다.
- MPJPE/angle 등 GT 지표는 진단 및 attribution에 계속 활용하지만 단독 승격 Gate가 아니다. GT가 부정확하거나 목적 Rig의 비율과 다르거나 의도적인 style edit인 경우에는 정성 판단과 목표 관계·제약을 함께 적용한다. Ground truth를 무조건 더 자연스러운 Animation이라고 가정하지 않는다.
- Prompt 따른 edit와 직접 edit의 causal controls(반대 지시, input swap/null/hold, preserve mask), 실제 변경 범위 및 사용자 의도 검증을 요구한다. 잘못된 동작의 고품질 렌더링, 단순 평균 자세, 누락/held frame을 성공으로 세지 않는다.
- Smoke, pilot, 조건부 추가 학습, full training/production validation을 가설의 중요도와 증거에 맞게 사용한다. GPU 사용 시간에 임의의 고정 상한을 기본적으로 걸지 않는다. 추가 계산의 가치·자원 가용성·사용자 지정 서버/장치와 중단 조건은 사전 명시하며, 근거 없는 장시간 학습은 권장하지 않는다.
- 역사적 Worklog/CASE, source, checkpoint, baseline, 실패 사례 및 현재 default를 보존한다. 별도 승인된 Batch만 실행하고, Automation 재개·branch/worktree 조작·기존 gate 완화·production schema migration은 이 계획에서 승인하지 않는다.

## 6. 문서 소유권과 실행 상태

- [PRODUCT_VISION.md](../PRODUCT_VISION.md)는 제품 목적/합의된 Architecture 방향을 소유한다. 이 문서는 그 방향의 실행 우선순위와 검증 원칙을 소유하는 living plan이다. 이전 [마스터 플랜](Summary_1_140/00_마스터_플랜.md)과 [프레임워크 현황](Summary_1_140/01_프레임워크_현황.md)은 해당 시기의 역사적 스냅샷이다.
- [Architecture_v3_FramePose.md](../Architecture_v3_FramePose.md), [Architecture_v2.md](../Architecture_v2.md), [COORDINATE_CONVENTIONS.md](../COORDINATE_CONVENTIONS.md), HMR-native 상태·실험 계약은 해당 범위에서 유지된다. 이 계획은 새로운 schema/API/coordinate convention을 확정하지 않는다.
- W159 이후 별도의 실행 Batch는 이 문서에서 발행하지 않는다. 다음 프롬프트는 Review 후 별도로 결정한다.
