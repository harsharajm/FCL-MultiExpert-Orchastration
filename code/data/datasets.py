import glob
import os
from abc import ABC, abstractmethod

import numpy as np
from torchvision import datasets, transforms


class iDataset(ABC):

    def __init__(self):

        self.trainset_data = np.array([])
        self.trainset_targets = np.array([], dtype=int)

        self.testset_data = np.array([])
        self.testset_targets = np.array([], dtype=int)

        self.labels_text = []

    @abstractmethod
    def download_data(self, args):
        # download data
        # set attrs
        #   - self.trainset_data
        #   - self.trainset_targets
        #   - self.testset_data
        #   - self.testset_targets
        #   - self.labels_text
        pass


class iCIFAR100(iDataset):
    use_path = False
    trainset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.RandomCrop(224, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    testset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def download_data(self, args):
        trainset = datasets.CIFAR100(root=args.datasets_dir, train=True, download=True)
        testset = datasets.CIFAR100(root=args.datasets_dir, train=False, download=True)

        self.trainset_data = trainset.data
        self.trainset_targets = np.array(trainset.targets)

        self.testset_data = testset.data
        self.testset_targets = np.array(testset.targets)

        self.labels_text = trainset.classes

class iTinyImageNet(iDataset):
    use_path = True
    trainset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.RandomCrop(224, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    testset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def download_data(self, args):
        dataset_path = os.path.join(args.datasets_dir, "tiny-imagenet-200")

        trainset_path = os.path.join(dataset_path, "train")
        testset_path = os.path.join(dataset_path, "val")  # NOTE: "val" is testset

        group_name_label_text_mapping = {}
        with open(os.path.join(dataset_path, "words.txt"), "r") as f:
            words_content = f.readlines()

        for line in words_content:
            group_name, label_text = line.split("\t")
            group_name_label_text_mapping[group_name] = label_text.strip()

        # trainset
        label_label_text_mapping = {}
        group_name_label_mapping = {}
        num_labels = 0
        for one in glob.glob(os.path.join(trainset_path, "*")):
            if os.path.isdir(one):
                group_name = os.path.basename(one)
                label_text = group_name_label_text_mapping[group_name]

                label_label_text_mapping[num_labels] = label_text
                group_name_label_mapping[group_name] = num_labels
                num_labels += 1

        self.trainset_data = []
        self.trainset_targets = []

        for path in glob.glob(os.path.join(trainset_path, "*/images/*.JPEG")):
            dir_name = os.path.basename(os.path.dirname(os.path.dirname(path)))
            label = group_name_label_mapping[dir_name]

            self.trainset_data.append(path)
            self.trainset_targets.append(label)

        # testset
        with open(os.path.join(testset_path, "val_annotations.txt"), "r") as f:
            val_annotations_content = f.readlines()

        file_name_group_name_mapping = {}
        for line in val_annotations_content:
            file_name, group_name, *_ = line.split("\t")
            file_name_group_name_mapping[file_name] = group_name

        self.testset_data = []
        self.testset_targets = []

        for path in glob.glob(os.path.join(testset_path, "images/*.JPEG")):
            file_name = os.path.basename(path)
            group_name = file_name_group_name_mapping[file_name]
            label = group_name_label_mapping[group_name]

            self.testset_data.append(path)
            self.testset_targets.append(label)

        self.trainset_data = np.array(self.trainset_data)
        self.trainset_targets = np.array(self.trainset_targets, dtype=int)
        self.testset_data = np.array(self.testset_data)
        self.testset_targets = np.array(self.testset_targets, dtype=int)

        self.labels_text = [label_label_text_mapping[label] for label in range(num_labels)]


class iImageNetR(iDataset):
    use_path = True
    trainset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.RandomCrop(224, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    testset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def download_data(self, args):
        dataset_path = os.path.join(args.datasets_dir, "imagenet-r")

        label_label_text_mapping = {}
        group_name_label_mapping = {}
        num_labels = 0
        with open(os.path.join(dataset_path, "README.txt"), "r") as f:
            dataset_readme_content = f.readlines()

        for line in dataset_readme_content:
            if line.startswith("n"):
                group_name = line.split(" ")[0].strip()
                label_text = " ".join(line.split(" ")[1:]).strip()

                label_label_text_mapping[num_labels] = label_text
                group_name_label_mapping[group_name] = num_labels
                num_labels += 1

        self.trainset_data = []
        self.trainset_targets = []
        self.testset_data = []
        self.testset_targets = []

        for group_name, label in group_name_label_mapping.items():
            files = glob.glob(os.path.join(dataset_path, group_name, "*"))
            num_files = len(files)

            num_files_for_test = int(num_files * 0.2) if num_files >= 5 else 1
            num_files_for_train = num_files - num_files_for_test

            files = np.array(files)
            np.random.shuffle(files)

            self.trainset_data.extend(files[:num_files_for_train])
            self.trainset_targets.extend([label] * num_files_for_train)
            self.testset_data.extend(files[num_files_for_train:])
            self.testset_targets.extend([label] * num_files_for_test)

        self.trainset_data = np.array(self.trainset_data)
        self.trainset_targets = np.array(self.trainset_targets, dtype=int)
        self.testset_data = np.array(self.testset_data)
        self.testset_targets = np.array(self.testset_targets, dtype=int)

        self.labels_text = [label_label_text_mapping[label] for label in range(num_labels)]


class iCUB200(iDataset):
    use_path = True
    trainset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.RandomCrop(224, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    testset_transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def download_data(self, args):
        dataset_path = os.path.join(args.datasets_dir, "cub200")

        label_label_text_mapping = {}
        group_name_label_mapping = {}
        num_labels = 0

        with open(os.path.join(dataset_path, "CUB_200_2011", "classes.txt"), "r") as f:
            classes_content = f.readlines()

        for line in classes_content:
            group_name = line.split(" ")[1].strip()
            label_text = " ".join(line.split(" ")[1:]).strip()
            label_text = label_text.split(".")[1]

            label_label_text_mapping[num_labels] = label_text
            group_name_label_mapping[group_name] = num_labels
            num_labels += 1

        train_test_split = {}
        with open(os.path.join(dataset_path, "CUB_200_2011", "train_test_split.txt"), "r") as f:
            train_test_split_content = f.readlines()
        for line in train_test_split_content:
            image_id, is_train = line.split(" ")
            train_test_split[image_id] = int(is_train)

        self.trainset_data = []
        self.trainset_targets = []
        self.testset_data = []
        self.testset_targets = []

        with open(os.path.join(dataset_path, "CUB_200_2011", "images.txt"), "r") as f:
            images_content = f.readlines()
        for line in images_content:
            image_id, sub_path = line.split(" ")
            path = os.path.join(dataset_path, "CUB_200_2011", "images", sub_path.strip())
            is_train = train_test_split[image_id]

            group_name = os.path.basename(os.path.dirname(sub_path))
            label = group_name_label_mapping[group_name]

            if is_train:
                self.trainset_data.append(path)
                self.trainset_targets.append(label)
            else:
                self.testset_data.append(path)
                self.testset_targets.append(label)

        self.trainset_data = np.array(self.trainset_data)
        self.trainset_targets = np.array(self.trainset_targets, dtype=int)
        self.testset_data = np.array(self.testset_data)
        self.testset_targets = np.array(self.testset_targets, dtype=int)

        self.labels_text = [label_label_text_mapping[label] for label in range(num_labels)]
