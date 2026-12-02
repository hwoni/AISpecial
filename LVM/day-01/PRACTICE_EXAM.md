# LVM Day 01 — ResNet18 실습 시험 대비
2026-12-02 / 전체 교육 Day 03
원본: [01_ResNet18_CIFAR10.ipynb](../Workspace/01_ResNet18_CIFAR10.ipynb), [02_DNN_CNN.pdf](../02_DNN_CNN.pdf) p.40.
교수님이 직접 언급한 사항을 필수 복습 대상으로 분류한다. 시험 범위는 8번까지, 9번부터 제외(교수님 명시). 개별 문항이 반드시 출제된다는 보장은 없으며, 아래 우선순위는 강의 메모를 반영한다. 실제 실행 및 결과 확인은 개인 실습 예정.

## 0. 실행 환경
PowerShell에서:
```powershell
conda activate env_aias_test
jupyter-lab
```
Workspace에서 Notebook을 열어 위부터 순서대로 실행한다. torch.cuda.is_available() 및 device 확인. 실제 GPU 사용 여부는 실행 결과로 확인한다.

## 1. Dataset — 교수님: 출제 가능성 높음
CIFAR-10: 10 classes, RGB 32×32, train 50,000/test 10,000. 클래스별 train 5,000/test 1,000.
```python
train_tfms = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])
```
Padding 4는 상하좌우 각각 4픽셀을 추가한다. 32×32 → 40×40 → 랜덤 32×32 Crop. 최종 픽셀 수는 동일하나 위치와 내용이 달라진다. Augmentation은 일반화를 돕기 위한 것. Test에는 랜덤 증강을 사용하지 않는다.
```python
def denorm(x):
    mean = torch.tensor(CIFAR10_MEAN).view(1,3,1,1)
    std = torch.tensor(CIFAR10_STD).view(1,3,1,1)
    return x * std + mean

images, labels = next(iter(train_loader))
images_dn = denorm(images[:16]).clamp(0,1)
grid = torchvision.utils.make_grid(images_dn, nrow=8)
plt.imshow(grid.permute(1,2,0))
plt.show()
print('labels:', [class_names[int(x)] for x in labels[:16]])
```
정규화 z=(x−mean)/std, 역정규화 x=z*std+mean. denorm은 증강을 취소하는 것이 아니다. images=(256,3,32,32), labels=(256,), 앞 16장=(16,3,32,32), grid는 CHW, 화면 출력을 위해 HWC로 permute. mean/std는 채널별 broadcast.
복습 질문: 패딩 후 crop 크기? 픽셀 수 변화? denorm 역할? CHW→HWC 코드? 답: 32×32, 동일, 픽셀값 역정규화, permute(1,2,0).

## 2. 모델 구성 — 교수님: 이론 p.40의 ResNet18 표와 비교 / 모델의 세부정보 변경 / bypass / 클래스 10개
```python
def build_resnet18_for_cifar10(num_classes: int = 10):
    model = models.resnet18(weights=None)
    print(model) # Before
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity() # bypass
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

model = build_resnet18_for_cifar10(num_classes).to(device)
print(model) # After
num_params = sum(p.numel() for p in model.parameters())
print(f'params: {num_params:,}')
```
weights=None: pretrained 미사용, from scratch. Layer를 새 객체로 할당해 구조 변경. Conv1 Weight (64,3,3,3)=1728. nn.Identity는 입력을 그대로 전달. FC 512→10. .to(device)는 parameter 및 buffer 이동. p.numel()은 텐서 원소 수.
| Stage | 원래 HWC | CIFAR HWC |
|---|---|---|
| Input | 224×224×3 | 32×32×3 |
| conv1 | 112×112×64 (7×7,s2) | 32×32×64 (3×3,s1) |
| maxpool | 56×56×64 | bypass |
| layer1 | 56×56×64 | 32×32×64 |
| layer2 | 28×28×128 | 16×16×128 |
| layer3 | 14×14×256 | 8×8×256 |
| layer4 | 7×7×512 | 4×4×512 |
| avgpool | 1×1×512 | 1×1×512 |
| fc | 1000 | 10 |
BasicBlock 안의 두 Conv는 서로 다른 Weight. 표의 [3×3,64; 3×3,64]×2는 두 Conv를 포함하는 Block 두 번 반복. 1+4+4+4+4+1=18. Skip은 F(x)+x, F(x)=0은 identity를 원하는 경우일 뿐. Shape가 변하는 Stage에서 projection 1×1 stride2로 맞춘다.
복습 질문: maxpool bypass 코드? 64는 무엇? 112는 무엇? 답: nn.Identity(), 출력 채널 수, H/W. 모델 print를 p.40 표와 비교.

## 3. 학습 유틸리티 — 교수님: 여기를 봐야 한다
**DataLoader에서 이미 batch로 나눠져 있으며 loader로 가져온다. Prediction → Loss → Gradient → Weight Update 중요. 1 Epoch 이후 test set으로 평가한다.**
```python
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    n = 0
    t0 = time.time()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
            logits = model(images) # prediction
            loss = criterion(logits, labels) # loss
        scaler.scale(loss).backward() # gradient
        scaler.step(optimizer) # weight update
        scaler.update()
        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_top1(logits.detach(), labels) * bs
        n += bs
    dt = time.time() - t0
    return total_loss / n, total_acc / n, dt
```
Batch 256, train 50,000 → 196 iterations, 마지막 80장. logits=(B,10), labels=(B,), loss scalar. zero_grad는 이전 gradient 초기화. CrossEntropyLoss는 raw logits와 정답 class index를 사용. AMP는 연산별 정밀도를 조절, GradScaler는 loss scale로 작은 gradient의 underflow를 줄이고 update 전 unscale. overflow 시 optimizer step이 생략될 수 있다. 샘플 수 가중 평균이므로 마지막 작은 Batch도 올바르게 반영된다.
```python
@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_acc = 0.0, 0.0
    n = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_top1(logits, labels) * bs
        n += bs
    return total_loss / n, total_acc / n
```
학습은 Weight 갱신, 평가에서는 갱신 없음. eval은 BN running stats 고정 및 dropout 비활성화, no_grad는 gradient 기록 비활성화(서로 다른 역할). 이 실습은 매 epoch test set을 validation으로 사용하나 일반적인 실험에서는 별도 validation set으로 모델 선택 후 test 최종 평가.
복습 질문: 학습 순서 4단계와 각 코드? gradient 초기화 이유? train/eval 차이? 한 Epoch iteration 수?

## 4. ResNet18 학습 — 설명만
CrossEntropyLoss, SGD(momentum, weight_decay), CosineAnnealingLR. 체크포인트 없으면 20 Epoch, 있으면 저장 모델에서 10 추가. 매 Epoch 학습 후 evaluate, 최고 정확도 모델 저장. 실제 코드에서는 optimizer/scheduler 상태를 이어받지 않고 새로 생성한다.

## 5. Inference — 설명만
```python
logits = model(images)
probs = F.softmax(logits, dim=1)
conf, pred = probs.max(dim=1)
```
학습된 Weight 로드, eval/no_grad, logits→softmax→확률→최대 확률(confidence) 및 클래스(pred). Confidence는 정답 보장 아님.

## 6. Confusion Matrix — 개인 학습 대상, 시험 범위 내
행=GT, 열=Pred, 대각선 정분류, 비대각선 오분류. 클래스별 정확도=대각선/행 합. 오분류 샘플 확인. 교수님의 별도 핵심 코드 강조는 기록되지 않음.

## 7. Activation Map 시각화 — 교수님 직접 강조, 반드시 볼 3줄
```python
def hook(m, i, o):
    activ['feat'] = o.detach().cpu()
h = layer.register_forward_hook(hook)
```
**o가 Activation Map을 가지고 있다. register_forward_hook 기억할 것.** m=module, i=input(일반적으로 tuple), o=output. detach는 gradient graph에서 분리, cpu는 CPU 이동. 등록 시점이 아니라 대상 Layer의 forward 완료 시 callback 호출.
```python
def capture_activation(model, layer_name, x_single):
    layer = get_module_by_name(model, layer_name)
    activ = {}
    def hook(m, i, o):
        activ['feat'] = o.detach().cpu()
    h = layer.register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        _ = model(x_single)
    h.remove()
    assert 'feat' in activ, f"Hook failed for layer {layer_name}"
    return activ['feat'][0]
```
교수님 메모: 원하는 Layer를 정의하고 네이밍해서 확인 가능.
```python
target_layers = {
    "Layer 1": "layer1.1.conv2",
    "Layer 2": "layer2.1.conv2",
    "Layer 3": "layer3.1.conv2",
    "Layer 4": "layer4.1.conv2"
}
```
표시 이름과 실제 경로 구분. layer1.1.conv2는 layer1의 두 번째 BasicBlock의 두 번째 Conv(인덱스 0부터). Skip 합산 이전의 Conv 출력. B,C,H,W에서 [0]으로 CHW 추출. Layer1=(64,32,32), Layer2=(128,16,16), Layer3=(256,8,8), Layer4=(512,4,4).
교수님 메모: 얼굴 예시 같은 계층적 특징을 시각화하려 해도 CIFAR-10은 32×32로 작아 제약이 있다. AI 보충: 깊은 맵이 반드시 얼굴 모양인 것은 아니다. Hook 제거 및 CPU 전송 오버헤드 주의.
복습 질문: hook 세 인자? Activation Map은 어느 인자? 등록 함수명? forward 호출이 필요한가? 제거 방법? 답: m,i,o / o / register_forward_hook / 필요 / h.remove().

## 8. Conv Kernel 시각화 — 교수님 직접 강조
**layer.weight.detach().cpu()를 봐야 한다.**
```python
def show_conv_kernels(model, layer_name='conv1', max_kernels=64):
    layer = get_module_by_name(model, layer_name)
    assert isinstance(layer, nn.Conv2d)
    w = layer.weight.detach().cpu()
    O, I, kH, kW = w.shape
    K = min(O, max_kernels)
```
O=출력 채널/필터 수, I=입력 채널(일반 conv 기준), kH/kW=커널 공간 크기. 실습 conv1=(64,3,3,3). max_kernels는 시각화할 개수 제한. RGB 입력은 커널을 RGB로 시각화 가능, 중간 층은 입력 채널 평균 등의 방법으로 표현.
| 비교 | Activation Map (7) | Kernel Weight (8) |
|---|---|---|
| 대상 | 입력에 대한 연산 결과 | 학습된 파라미터 |
| 핵심 | register_forward_hook, o.detach().cpu() | layer.weight.detach().cpu() |
| Shape | BCHW | OIHW (일반 conv) |
| 입력에 따라 변함 | 예 | 아니오(Weight 고정 시) |
| Forward 필요 | 예 | 아니오 |
복습 질문: 두 방식의 코드 및 Shape 차이? Conv1 Weight Shape?

## 시험 제외 — 교수님 명시
9 Grad-CAM, 10 Receptive Field 추가 실습, 11 t-SNE, 12 ONNX/Netron. 이 제외는 실습 번호 기준이며 이론 강의의 Receptive Field까지 시험 제외라는 의미는 아니다.

## 시험 직전 체크리스트
- [ ] 1번: CIFAR-10, RandomCrop padding, normalize/denorm, CHW/HWC
- [ ] 2번: p.40 비교, conv1 변경, Identity bypass, FC 10, BasicBlock ×2
- [ ] 3번: Prediction→Loss→Gradient→Weight Update 코드 순서, 매 Epoch evaluate
- [ ] 4~6번: 학습/추론/평가 개념 복습
- [ ] 7번: 교수님 강조 3줄을 보지 않고 작성, o 의미와 Layer 경로 해석
- [ ] 8번: layer.weight.detach().cpu(), OIHW, 7번과 차이
- [ ] 개인 실습으로 실제 실행 결과 확인(현재 미완료)
