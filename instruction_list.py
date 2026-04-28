import pandas as pd
import urllib.request
import zipfile
import os

url = "https://d396qusza40orc.cloudfront.net/getdata%2Fprojectfiles%2FUCI%20HAR%20Dataset.zip"
zip_path = "human_activity.zip"
extract_path = "UCI HAR Dataset"

if os.path.exists(extract_path):
    pass
elif os.path.exists(zip_path):
    print("Đã tải file nén, đang tiến hành giải nén")
    with zipfile.ZipFile(zip_path, 'r') as ThuMuc:
        ThuMuc.extractall()
    print("Giải nén hoàn tất.")
else:
    print("Đang thực hiện tải file về:")
    urllib.request.urlretrieve(url, zip_path)
    print("Thực hiện giải nén:")
    with zipfile.ZipFile(zip_path, 'r') as ThuMuc:
        ThuMuc.extractall()

print("Dữ liệu đã được tải về")

# 1. Đọc danh sách tên thuộc tính ban đầu
features = pd.read_csv(f"{extract_path}/features.txt",
                       sep=r'\s+', header=None, names=['Index', 'FeatureName'])

# 2. Xử lý trùng lặp: Thêm hậu tố .1, .2... cho các tên xuất hiện nhiều lần
feature_names = []
count_dict = {}

for name in features['FeatureName']:
    if name in count_dict:
        count_dict[name] += 1
        feature_names.append(f"{name}.{count_dict[name]}")
    else:
        count_dict[name] = 0
        feature_names.append(name)

feature_names_vector = features['FeatureName']
print(f"Tổng cộng có: {len(feature_names_vector)} thuộc tính.")

X_train = pd.read_csv(f"{extract_path}/train/X_train.txt",
                      sep=r'\s+', header=None, names=feature_names)
y_train = pd.read_csv(f"{extract_path}/train/y_train.txt",
                      sep=r'\s+', header=None, names=['Activity'])
subject_train = pd.read_csv(
    f"{extract_path}/train/subject_train.txt", sep=r'\s+', header=None, names=['Subject'])

X_test = pd.read_csv(f"{extract_path}/test/X_test.txt",
                     sep=r'\s+', header=None, names=feature_names)
y_test = pd.read_csv(f"{extract_path}/test/y_test.txt",
                     sep=r'\s+', header=None, names=['Activity'])
subject_test = pd.read_csv(
    f"{extract_path}/test/subject_test.txt", sep=r'\s+', header=None, names=['Subject'])

# Merge
# Merge theo cột cho từng tập
train_data = pd.concat([subject_train, y_train, X_train], axis=1)
test_data = pd.concat([subject_test, y_test, X_test], axis=1)

# Merge theo dòng giữa tập Train và Test
all_data = pd.concat([train_data, test_data], ignore_index=True)

# Lọc các cột cần thiết
selected_data = all_data.filter(
    regex=r'Subject|Activity|mean\(\)|std\(\)').copy()

# Ánh xạ ID sang Label cho Activity
activity_labels = pd.read_csv(
    f"{extract_path}/activity_labels.txt", sep=r'\s+', header=None, names=['ID', 'Label'])
activity_dict = dict(zip(activity_labels['ID'], activity_labels['Label']))
selected_data['Activity'] = selected_data['Activity'].map(activity_dict)

# Định nghĩa các pattern cần thay thế theo đúng thứ tự logic
rename_patterns = {
    r'^t': 'Time domain: ',
    r'^f': 'Frequency domain: ',
    r'mean\(\)': 'mean value',
    r'std\(\)': 'standard deviation value',
    r'-X': ' on X axis',
    r'-Y': ' on Y axis',
    r'-Z': ' on Z axis',
    r'AccJerk': 'acceleration jerk',
    r'Acc': 'acceleration',
    r'GyroJerk': 'angular velocity jerk',
    r'Gyro': 'angular velocity',
    r'Mag': 'magnitude',
    r'-': ', '  # Đặt cuối để không ảnh hưởng các pattern trục XYZ
}

# Thực thi thay thế
for pattern, replacement in rename_patterns.items():
    selected_data.columns = selected_data.columns.str.replace(
        pattern, replacement, regex=True)

# Bước 7: Nhóm và tính trung bình
tidy_data = selected_data.groupby(['Subject', 'Activity']).mean().reset_index()

# Bước 9: Lưu thành CSV
tidy_data.to_csv("tidy_data.csv", index=False)

print("Đã hoàn tất quy trình tiền xử lý!")
print(
    f"Kích thước bộ dữ liệu Tidy thu được: {tidy_data.shape[0]} dòng, {tidy_data.shape[1]} thuộc tính.")
