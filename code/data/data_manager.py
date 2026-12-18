import copy
import random
from collections import defaultdict, Counter

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from data.datasets import iCIFAR100, iTinyImageNet, iImageNetR, iCUB200


class DataManager:

    def __init__(self, args):
        self.args = args

        self.dataset_name = self.args.dataset.lower()
        self.dataset = self.load_dataset()
        self.dataset.download_data(self.args)
        self.dataset_labels = np.sort(np.unique(self.dataset.trainset_targets))
        self.num_labels = len(self.dataset_labels)

        self.clients = list(range(self.args.num_clients))
        self.split_dataset()

    def load_dataset(self):
        if self.dataset_name == "cifar100":
            return iCIFAR100()
        elif self.dataset_name == "tinyimagenet":
            return iTinyImageNet()
        elif self.dataset_name == "imagenetr":
            return iImageNetR()
        elif self.dataset_name == "cub200":
            return iCUB200()
        else:
            raise ValueError("Dataset not supported")

    def split_dataset(self):

        self.data_distribution = np.zeros((self.args.num_tasks, self.args.num_clients, len(self.dataset_labels)), dtype=int)
        if self.args.split_mode == "iid":
            self.split_mode_iid()
        elif self.args.split_mode == "quantity_based_skew":
            self.split_mode_non_iid_quantity_based_skew()
        elif self.args.split_mode == "distribution_based_skew":
            self.split_mode_non_iid_distribution_based_skew()
        else:
            raise ValueError("Mode not supported")

        trainset_data_per_label = {label: [] for label in self.dataset_labels}
        for label in self.dataset_labels:
            trainset_data_per_label[label] = self.dataset.trainset_data[self.dataset.trainset_targets == label]
            trainset_data_per_label[label] = np.random.permutation(trainset_data_per_label[label])
        self.trainset_data_per_label = trainset_data_per_label

        trainset_data_used_per_label = {label: 0 for label in self.dataset_labels}

        self.tasks_clients_train_data = [[None for _ in range(self.args.num_clients)] for _ in range(self.args.num_tasks)]
        for task_index in range(self.args.num_tasks):
            for client_index in range(self.args.num_clients):
                client_data = []
                client_targets = []
                client_summary = {}
                for label in self.dataset_labels:
                    num_samples = self.data_distribution[task_index, client_index, label]

                    client_data.extend(trainset_data_per_label[label][trainset_data_used_per_label[label] : trainset_data_used_per_label[label] + num_samples])
                    client_targets.extend([label] * num_samples)
                    if num_samples > 0:
                        client_summary[label] = num_samples

                    trainset_data_used_per_label[label] += num_samples

                self.tasks_clients_train_data[task_index][client_index] = [iData(client_data, client_targets, self.dataset.trainset_transform, self.dataset.use_path), client_summary]
        print("tasks_clients_train_data:")
        for task_index in range(self.args.num_tasks):
            print(f"task {task_index}:")
            for client_index in range(self.args.num_clients):
                print(f"task {task_index} client {client_index}: {len(self.tasks_clients_train_data[task_index][client_index][0])} {self.tasks_clients_train_data[task_index][client_index][1]}")
        print()

        # test
        testset_data_per_label = {label: [] for label in self.dataset_labels}
        for label in self.dataset_labels:
            testset_data_per_label[label] = self.dataset.testset_data[self.dataset.testset_targets == label]
        self.testset_data_per_label = testset_data_per_label

    def get_client_train_data(self, task_index, client_index):
        return self.tasks_clients_train_data[task_index][client_index][0]

    def get_client_train_data_summary(self, task_index, client_index):
        if not self.tasks_clients_train_data[task_index][client_index]:
            return None
        return self.tasks_clients_train_data[task_index][client_index][1]

    def get_task_train_data_summary(self, task_index):
        summary = defaultdict(int)
        for client_index in range(self.args.num_clients):
            client_summary = self.get_client_train_data_summary(task_index, client_index)
            if client_summary:
                for label, num_samples in client_summary.items():
                    summary[label] += num_samples
        return summary

    def get_tasks_clients_train_data(self):
        data = []

        for task_index in range(self.args.num_tasks):
            clients_data = []
            for client_index in range(self.args.num_clients):
                clients_data.append(self.get_client_train_data(task_index, client_index))

            data.append(clients_data)

        return data

    def get_train_data(self, labels):
        data = []
        targets = []
        for label in labels:
            data.extend(self.trainset_data_per_label[label])
            targets.extend([label] * len(self.trainset_data_per_label[label]))
        return iData(data, targets, self.dataset.trainset_transform, self.dataset.use_path)

    def get_test_data(self, labels):
        data = []
        targets = []
        for label in labels:
            data.extend(self.testset_data_per_label[label])
            targets.extend([label] * len(self.testset_data_per_label[label]))
        return iData(data, targets, self.dataset.testset_transform, self.dataset.use_path)

    def get_labels_all_new_old(self, task_index):
        labels = []
        labels_new = list(self.get_task_train_data_summary(task_index).keys())
        labels_old = []

        for index in range(task_index + 1):
            labels.extend(self.get_task_train_data_summary(index).keys())

            if index > 0:
                labels_old.extend(self.get_task_train_data_summary(index - 1).keys())

        return labels, labels_new, labels_old

    def get_labels_text(self):
        return self.dataset.labels_text

    def split_mode_iid(self):
        labels_count = np.bincount(self.dataset.trainset_targets)

        num_tasks = self.args.num_tasks
        labels = np.random.permutation(len(self.dataset_labels))
        labels_each_task = np.array_split(labels, num_tasks)
        labels_each_task = np.array(labels_each_task)

        while True:
            client_each_task = [[] for _ in range(num_tasks)]
            for task_index in range(num_tasks):
                client_each_task[task_index] = np.random.permutation(self.clients)[: self.args.num_clients_local_train]

            if np.unique(np.concatenate(client_each_task, axis=0)).shape[0] == self.args.num_clients:
                break
        client_each_task = np.array(client_each_task)

        for task_index in range(num_tasks):
            num_client_samples = np.zeros(len(self.dataset_labels), dtype=int)
            num_client_this_task = len(client_each_task[task_index])

            for label in labels_each_task[task_index]:
                num_client_samples[label] = labels_count[label] // num_client_this_task

            for client_index in client_each_task[task_index]:
                self.data_distribution[task_index, client_index] = copy.deepcopy(num_client_samples)  # NOTE: SET self.data_distribution

    def split_mode_non_iid_quantity_based_skew(self):
        labels_count = np.bincount(self.dataset.trainset_targets)

        num_tasks = self.args.num_tasks
        labels = np.random.permutation(len(self.dataset_labels))
        labels_each_task = np.array_split(labels, num_tasks)
        labels_each_task = np.array(labels_each_task)

        while True:
            client_each_task = [[] for _ in range(num_tasks)]
            for task_index in range(num_tasks):
                client_each_task[task_index] = np.random.permutation(self.clients)[: self.args.num_clients_local_train]

            if np.unique(np.concatenate(client_each_task, axis=0)).shape[0] == self.args.num_clients:
                break
        client_each_task = np.array(client_each_task)

        # data distribution
        for task_index in range(num_tasks):

            while True:
                clients_chosen_labels = {client_index: [] for client_index in client_each_task[task_index]}

                if self.args.split_alpha * self.args.num_clients_local_train > len(labels_each_task[task_index]):
                    for client_index in client_each_task[task_index]:
                        k = self.args.split_alpha
                        if len(labels_each_task[task_index]) < k:
                            k = len(labels_each_task[task_index])
                        labels = random.sample(list(labels_each_task[task_index]), k=k)

                        clients_chosen_labels[client_index] = labels
                else:
                    sequence = np.random.permutation(labels_each_task[task_index])

                    for i, client_index in enumerate(client_each_task[task_index]):
                        labels = sequence[i * self.args.split_alpha : (i + 1) * self.args.split_alpha]
                        clients_chosen_labels[client_index] = labels

                chosen_labels = np.concatenate(list(clients_chosen_labels.values())).tolist()

                clients_chosen_labels_count = {client_index: dict(Counter(labels)) for client_index, labels in clients_chosen_labels.items()}
                chosen_labels_count = dict(Counter(chosen_labels))

                if not self.args.force_cover_all_labels:
                    break

                if self.args.split_alpha * self.args.num_clients_local_train < len(labels_each_task[task_index]):
                    # cannot cover all labels
                    print("cannot cover all labels")
                    break

                if np.unique(chosen_labels).shape[0] == len(labels_each_task[task_index]):
                    # every label at least in one client
                    break

            for client_index in client_each_task[task_index]:
                for label in clients_chosen_labels[client_index]:
                    num_total_label_samples = labels_count[label]
                    num_collection = int(num_total_label_samples / self.args.num_clients)

                    num_client_label_samples = num_collection * clients_chosen_labels_count[client_index][label]  # NOTE: num_collection * 1

                    self.data_distribution[task_index, client_index, label] = num_client_label_samples  # NOTE: SET self.data_distribution

            for client_index in client_each_task[task_index]:
                print(f"client {client_index}: {clients_chosen_labels_count[client_index]}")
            print()

    def split_mode_non_iid_distribution_based_skew(self):
        labels_count = np.bincount(self.dataset.trainset_targets)

        num_tasks = self.args.num_tasks
        labels = np.random.permutation(len(self.dataset_labels))
        labels_each_task = np.array_split(labels, num_tasks)
        labels_each_task = np.array(labels_each_task)

        while True:
            client_each_task = [[] for _ in range(num_tasks)]
            for task_index in range(num_tasks):
                client_each_task[task_index] = np.random.permutation(self.clients)[: self.args.num_clients_local_train]

            if np.unique(np.concatenate(client_each_task, axis=0)).shape[0] == self.args.num_clients:
                # every client at least in one task
                break
        client_each_task = np.array(client_each_task)
        # data distribution
        for task_index in range(num_tasks):
            clients_labels_proportions = {client_index: {label: 0.0 for label in labels_each_task[task_index]} for client_index in client_each_task[task_index]}
            for label in labels_each_task[task_index]:
                ps = np.random.dirichlet(np.repeat(self.args.split_beta, len(client_each_task[task_index])))
                for i, client_index in enumerate(client_each_task[task_index]):
                    clients_labels_proportions[client_index][label] = ps[i]

            for client_index in client_each_task[task_index]:
                for label in clients_labels_proportions[client_index]:
                    num_total_label_samples = labels_count[label]
                    num_client_label_samples = int(num_total_label_samples * clients_labels_proportions[client_index][label])

                    self.data_distribution[task_index, client_index, label] = num_client_label_samples  # NOTE: SET self.data_distribution

            print(f"task {task_index}:")
            for client_index in client_each_task[task_index]:
                str_labels_proportions = {label: f"{proportion:.4f}" for label, proportion in clients_labels_proportions[client_index].items()}
                print(f"client {client_index}: {str_labels_proportions}")
            print()


class iData(Dataset):
    def __init__(self, data, targets, transform, use_path, return_raw=False):
        self.data = data
        self.targets = targets
        self.transform = transform
        self.use_path = use_path

        self.return_raw = return_raw

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if self.use_path:
            img = Image.open(self.data[index])
        else:
            img = Image.fromarray(self.data[index])

        if self.transform and not self.return_raw:
            img = self.transform(img.convert("RGB"))
        label = self.targets[index]

        return img, label

    def enable_return_raw(self):
        self.return_raw = True
        return self
