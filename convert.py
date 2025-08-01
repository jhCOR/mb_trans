import numpy as np
import scipy.io as sio
import os
import cv2
import glob
from tqdm import tqdm
import random
from collections import defaultdict

# --- 1. I/Q 데이터 로더 (기존과 동일) ---
def binload_iq(sPath, sPrecision, aSize):
    """바이너리 파일에서 I/Q 데이터를 로드하고 복소수 배열로 변환합니다."""
    try:
        A = np.fromfile(sPath, dtype=sPrecision)
        A_iq = A[0::2] + 1j * A[1::2]
        A_re = np.reshape(A_iq, aSize, order='F')
        return A_re
    except FileNotFoundError:
        print(f"오류: {sPath}에서 파일을 찾을 수 없습니다.")
        return None
    except Exception as e:
        print(f"'{os.path.basename(sPath)}' 처리 중 오류 발생: {e}")
        return None

# --- 2. (수정) 그룹화된 .bin 파일 목록을 처리하는 함수 ---
def process_grouped_bin_files(file_groups, output_dir, nEig_s, nEig_e):
    """
    주어진 그룹화된 .bin 파일 목록을 프레임 단위로 처리하여 지정된 디렉토리에 이미지로 저장합니다.
    파일 그룹은 각기 다른 파라미터 파일('stParam.mat')을 가질 수 있습니다.

    Args:
        file_groups (dict): {'param_path': [bin_file_list]} 형태의 딕셔너리.
        output_dir (str): 생성된 이미지를 저장할 디렉토리 경로.
        nEig_s (int): SVD 필터링 시작 고유값.
        nEig_e (int): SVD 필터링 끝 고유값.
    """
    if not file_groups:
        print(f"경고: 처리할 파일 그룹이 없어 {os.path.basename(output_dir)} 생성을 건너뜁니다.")
        return

    os.makedirs(output_dir, exist_ok=True)
    total_files = sum(len(files) for files in file_groups.values())
    print(f"▶ {len(file_groups)}개 그룹의 총 {total_files}개 파일을 처리하여 '{output_dir}'에 저장합니다.")

    # tqdm을 위한 전체 진행 바
    pbar = tqdm(total=total_files, desc=f"Processing for {os.path.basename(output_dir)}")

    # 각 파라미터 그룹별로 파일 처리
    for param_path, bin_file_list in file_groups.items():
        # 파라미터 파일 로드 (그룹별로 한 번만)
        try:
            stParam = sio.loadmat(param_path)
            stG = stParam['stParam'][0, 0]['stG'][0, 0]
            nZdim, nXdim, nFdim = int(stG['nZdim'][0, 0]), int(stG['nXdim'][0, 0]), int(stG['nFdim'][0, 0])
        except Exception as e:
            print(f"오류: 파라미터 파일 '{param_path}' 로드 실패. 이 그룹의 파일들을 건너뜁니다 {e}")
            pbar.update(len(bin_file_list)) # 건너뛰는 만큼 진행 바 업데이트
            continue

        # 현재 그룹의 .bin 파일들 처리
        for bin_path in bin_file_list:
            vIQ_zxf = binload_iq(bin_path, np.float32, (nZdim, nXdim, nFdim))

            if vIQ_zxf is None:
                pbar.update(1)
                continue

            center_frame = 250
            half_window = 100
            start_idx = max(center_frame - half_window, 0)
            end_idx = min(center_frame + half_window, 500)
            vIQ_crop = vIQ_zxf[:, :, start_idx:end_idx]
            vIQ_zxf = vIQ_crop
            slices_nFdim = end_idx - start_idx

            # SVD 필터링
            mIQ_pf = vIQ_zxf.reshape((nZdim * nXdim, slices_nFdim), order='F')
            _, _, Vh = np.linalg.svd(mIQ_pf.T.conj() @ mIQ_pf, full_matrices=False)
            mV = Vh.T
            mV_f = mV[:, nEig_s - 1 : nEig_e]
            mIQ_filt_pf = mIQ_pf @ mV_f @ mV_f.T.conj()
            vIQ_filt_zxf = mIQ_filt_pf.reshape((nZdim, nXdim, slices_nFdim), order='F')
            vEnv_zxf = np.abs(vIQ_filt_zxf)

            # 각 프레임을 개별 이미지로 저장
            base_filename = os.path.splitext(os.path.basename(bin_path))[0]
            for fidx in range(slices_nFdim):
                single_frame = vEnv_zxf[:, :, fidx]
                
                # 8비트 이미지로 정규화
                img_min, img_max = np.min(single_frame), np.max(single_frame)
                if img_max - img_min > 0:
                    normalized_frame = (single_frame - img_min) / (img_max - img_min)
                else:
                    normalized_frame = np.zeros_like(single_frame)
                image_8bit = (normalized_frame * 255).astype(np.uint8)

                # PNG 파일로 저장
                output_filename = f"{base_filename}_frame_{fidx:04d}.png"
                save_path = os.path.join(output_dir, output_filename)
                cv2.imwrite(save_path, image_8bit)
            
            pbar.update(1)
    pbar.close()

# --- 3. (신규) 하위 폴더를 재귀적으로 탐색하고 파일을 분할하는 함수 ---
def find_and_split_files_recursively(base_path, random_seed):
    """
    주어진 경로에서 'BfData_x2' 폴더를 재귀적으로 찾고, 각 폴더 내의 .bin 파일들을
    train, val, test 세트로 분할하여 그룹화된 딕셔너리로 반환합니다.

    Args:
        base_path (str): 탐색을 시작할 최상위 경로.
        random_seed (int): 재현성을 위한 랜덤 시드.

    Returns:
        tuple: (train_groups, val_groups, test_groups)
               각각은 {'param_path': [file_list]} 형태의 딕셔너리.
    """
    print(f"'{base_path}' 경로에서 하위 폴더를 탐색합니다...")
    # `BfData_x2` 이름의 모든 하위 디렉토리를 찾음
    data_dirs = glob.glob(os.path.join(base_path, '**', 'BfData_x2'), recursive=True)
    filtered_dirs = [d for d in data_dirs if 'ulm' in d]

    # print("\n".join([item for item in filtered_dirs]))
    if not filtered_dirs:
        print(f"경고: '{base_path}'에서 'BfData_x2' 폴더를 찾지 못했습니다.")
        return {}, {}, {}

    print(f"총 {len(filtered_dirs)}/{len(data_dirs)}개의 'BfData_x2' 폴더(마우스 데이터)를 찾았습니다.")

    train_groups = defaultdict(list)
    val_groups = defaultdict(list)
    test_groups = defaultdict(list)

    random.seed(random_seed)

    # 찾은 각 데이터 디렉토리(마우스)에 대해 반복
    for data_dir in filtered_dirs:
        param_path = os.path.join(data_dir, 'stParam.mat')
        if not os.path.exists(param_path):
            print(f"경고: 파라미터 파일 '{param_path}'를 찾을 수 없어 해당 폴더를 건너뜁니다.")
            continue
        
        # 현재 디렉토리의 모든 .bin 파일 목록 가져오기
        all_bin_files = sorted(glob.glob(os.path.join(data_dir, 'vBfData_izxf_*.bin')))
        if not all_bin_files:
            continue

        # 파일 목록을 섞고 8:1:1 비율로 분할 (마우스 단위로 분할)
        random.shuffle(all_bin_files)
        n_files = len(all_bin_files)
        train_end = int(n_files * 0.8)
        val_end = train_end + int(n_files * 0.1)

        # 분할된 파일 목록을 파라미터 경로를 키로 하여 딕셔너리에 추가
        train_groups[param_path].extend(all_bin_files[:train_end])
        val_groups[param_path].extend(all_bin_files[train_end:val_end])
        test_groups[param_path].extend(all_bin_files[val_end:])
    
    return dict(train_groups), dict(val_groups), dict(test_groups)


# --- 4. 메인 실행 블록 (수정) ---
if __name__ == '__main__':
    # --- 설정 ---
    # 📁 원본 데이터 상위 경로
    # 예시: /home/user/dataset/transcranial/
    domain_A_path = '/home/elicer/compressed/transcranial' 
    # 예시: /home/user/dataset/openskull/
    domain_B_path = '/home/elicer/compressed/openskull'

    # 🖼️ CycleGAN 데이터셋을 저장할 기본 경로
    output_base_path = '/home/elicer/ULM_transfer/dataset/cyclegan_frames_dataset_split_middletime'

    # 🔬 SVD 필터링 파라미터
    SVD_EIG_START = 30
    SVD_EIG_END = 300
    
    # 🎲 재현성을 위한 랜덤 시드
    RANDOM_SEED = 42

    # --- 데이터 처리 실행 ---
    for domain_label, domain_path in [('A', domain_A_path), ('B', domain_B_path)]:
        print(f"\n--- 도메인 '{domain_label}' 처리 시작: {domain_path} ---")

        # 1. 재귀적으로 파일 찾기 및 분할
        train_groups, val_groups, test_groups = find_and_split_files_recursively(domain_path, RANDOM_SEED)
        
        # 파일 개수 통계 출력
        n_train = sum(len(files) for files in train_groups.values())
        n_val = sum(len(files) for files in val_groups.values())
        n_test = sum(len(files) for files in test_groups.values())
        n_total = n_train + n_val + n_test
        
        if n_total == 0:
            print(f"도메인 '{domain_label}'에서 처리할 파일을 찾지 못했습니다.")
            continue
            
        print(f"도메인 '{domain_label}' -> 총 {n_total}개 파일 분할 완료.")
        print(f"Train: {n_train}, Val: {n_val}, Test: {n_test}")

        # 2. 각 세트별로 파일 처리 및 저장
        process_grouped_bin_files(
            train_groups,
            os.path.join(output_base_path, f'train{domain_label}'),
            SVD_EIG_START, SVD_EIG_END
        )
        process_grouped_bin_files(
            val_groups,
            os.path.join(output_base_path, f'val{domain_label}'),
            SVD_EIG_START, SVD_EIG_END
        )
        process_grouped_bin_files(
            test_groups,
            os.path.join(output_base_path, f'test{domain_label}'),
            SVD_EIG_START, SVD_EIG_END
        )

    print("\n✅ 모든 데이터 프레임의 분할 및 이미지 변환이 완료되었습니다.")
    print(f"CycleGAN 학습 데이터셋이 다음 경로에 생성되었습니다: {output_base_path}")
