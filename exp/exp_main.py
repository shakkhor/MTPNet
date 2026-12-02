from data.data_provider import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, visual, process_one_batch
from utils.metrics import metric
from models import SVPNet, SVPNet_Linear, Dozerformer, Dozerformer_Linear, Dozerformer_NoDec

import numpy as np
import torch
import torch.nn as nn
from torch import optim
try:
    import wandb
except ImportError:
    wandb = None
import os
import time
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)
        self.args.device = self.device

    def _build_model(self):
        model_dict = {
            # SVPNet: Sparse Variate Pyramid Network. The MTPNet names are its old names, kept for scripts/trial_scripts
            'SVPNet': SVPNet,
            'SVPNet_Linear': SVPNet_Linear,
            'MTPNet': SVPNet,
            'MTPNet_Linear': SVPNet_Linear,
            'Dozerformer': Dozerformer,
            'Dozerformer_Linear': Dozerformer_Linear,
            'Dozerformer_NoDec': Dozerformer_NoDec,
        }
        model = model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model


    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.args.learning_rate, betas=(0.9, 0.99))
        return optimizer

    def _select_LR_scheduler(self, optimizer):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=self.args.train_epochs)
        return scheduler

    def _select_criterion(self):
        criterion = nn.L1Loss(reduction='mean') if self.args.loss == 'L1' else nn.MSELoss(reduction='mean')
        return criterion

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        optimizer = self._select_optimizer()
        scheduler = self._select_LR_scheduler(optimizer)
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
        else:
            scaler = None
        # cost of the run, reported in the test results
        self.epoch_times = []
        if self.args.use_gpu:
            torch.cuda.reset_peak_memory_stats(self.device)
        for epoch in range(self.args.train_epochs):
            epoch_time = time.time()
            self.model.train()

            train_loss = []
            for i, (batch_x, batch_y) in enumerate(train_loader):
                optimizer.zero_grad()

                outputs, batch_y = process_one_batch(self.model, batch_x, batch_y, self.args)

                loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()


            self.epoch_times.append(time.time() - epoch_time)
            train_loss = np.average(train_loss)

            # Run validation and test
            vali_loss = self.vali(vali_data, vali_loader, criterion, epoch)
            test_loss = self.vali(test_data, test_loader, criterion, epoch)

            scheduler.step(epoch)
            self.model.epoch += 1

            print("Epoch: {:3d}, Steps: {:3d}, cost time: {:5.2f} | Train Loss: {:5.4f} Vali Loss: {:5.4f} Test Loss: {:5.4f}".format(
                epoch + 1, train_steps, (time.time() - epoch_time), train_loss, vali_loss, test_loss))
            if wandb is not None and wandb.run is not None:
                wandb.log({'epoch': epoch + 1, 'train_loss': train_loss, 'vali_loss': vali_loss, 'test_loss': test_loss})
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location='cpu'))

        return self.model

    def vali(self, vali_data, vali_loader, criterion, epoch=None):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(vali_loader):
                outputs, batch_y = process_one_batch(self.model, batch_x, batch_y, self.args)

                outputs = outputs.detach().cpu()
                batch_y = batch_y.detach().cpu()

                loss = criterion(outputs, batch_y)
                total_loss.append(loss.detach().item())

        total_loss = np.average(total_loss)

        self.model.train()
        return total_loss

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(test_loader):
                outputs, batch_y = process_one_batch(self.model, batch_x, batch_y, self.args)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, corr = metric(preds, trues)
        cost = self._cost()

        print('mse:{}, mae:{}'.format(mse, mae))
        print('params:{}, epoch_time_s:{:.2f}, peak_mem_mb:{:.1f}'.format(*cost))
        if wandb is not None and wandb.run is not None:
            wandb.run.summary.update({'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'MSPE': mspe, 'CORR': corr,
                                      'params': cost[0], 'epoch_time_s': cost[1], 'peak_mem_mb': cost[2]})
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, params:{}, epoch_time_s:{:.2f}, peak_mem_mb:{:.1f}'.format(mse, mae, *cost))
        f.write('\n')
        f.write('\n')
        f.close()

        self._write_readable_result(setting, mae, mse, rmse, mape, mspe, corr, cost)

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe, corr]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)


        return

    def _cost(self):
        # parameter count, mean training time per epoch, peak GPU memory during training and testing
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        epoch_times = getattr(self, 'epoch_times', [])
        epoch_time = float(np.mean(epoch_times)) if epoch_times else 0.0
        peak_mem = torch.cuda.max_memory_allocated(self.device) / 2 ** 20 if self.args.use_gpu else 0.0
        return n_params, epoch_time, peak_mem

    def _write_readable_result(self, setting, mae, mse, rmse, mape, mspe, corr, cost):
        args = self.args
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        lines = [
            '## {} — {} ({}) on {}'.format(timestamp, args.model, args.mode, args.data),
            '',
            '`{}`'.format(setting),
            '',
            '| Param | Value |',
            '|---|---|',
            '| seq_len | {} |'.format(args.seq_len),
            '| label_len | {} |'.format(args.label_len),
            '| pred_len | {} |'.format(args.pred_len),
            '| patch_size | {} |'.format(args.patch_size),
            '| embed_dim | {} |'.format(args.embed_dim),
            '| H_depth | {} |'.format(args.H_depth),
            '| n_heads | {} |'.format(args.n_heads),
            '| encoder_depth | {} |'.format(args.encoder_depth),
            '| decoder_depth | {} |'.format(args.decoder_depth),
            '| variate_attn | L={} d={} ff={} |'.format(args.variate_layers, args.variate_d_model, args.variate_d_ff),
            '| seed | {} |'.format(args.seed),
            '| ablation | {} |'.format(args.des or '-'),
            '',
            '| Metric | Value |',
            '|---|---|',
            '| MSE | {:.4f} |'.format(mse),
            '| MAE | {:.4f} |'.format(mae),
            '| RMSE | {:.4f} |'.format(rmse),
            '| MAPE | {:.4f} |'.format(mape),
            '| MSPE | {:.4f} |'.format(mspe),
            '| CORR | {:.4f} |'.format(corr),
            '| params | {} |'.format(cost[0]),
            '| epoch time (s) | {:.2f} |'.format(cost[1]),
            '| peak GPU memory (MB) | {:.1f} |'.format(cost[2]),
            '',
            '---',
            '',
        ]

        with open('results_readable.md', 'a') as f:
            f.write('\n'.join(lines) + '\n')

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                outputs, batch_y = process_one_batch(self.model, batch_x, batch_y, self.args)
                outputs = outputs.detach().cpu().numpy()
                pred = outputs
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        np.save(folder_path + 'real_prediction.npy', preds)
        return


