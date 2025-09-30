import os
import time
import glob
import shutil
import random
import argparse
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, resnext50_32x4d
from senet import se_resnext50_32x4d

from model import StrongNet
from dataset import CLSDataset
from loss import CLSLoss, TripletLoss

parser = argparse.ArgumentParser()
parser.add_argument('--arch', default='mobilenet_v2', help='resnet50 | mobilenet_v2 | resnext50| se_resnext50_32x4d')
parser.add_argument('--num_class', type=int, default=78)
parser.add_argument('--root', default='/home/liwx/data/Proj_fire/sequence_frame/data')
parser.add_argument('--test_phase', action='store_true')
parser.add_argument('--MODEL_PATH', default='data')
parser.add_argument('--log_path', default='log')
parser.add_argument('--BATCH', type=int, default=12)
parser.add_argument('--EPOCHS', type=int, default=100)
parser.add_argument('--lr', type=float, default=0.0005)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--resume', action='store_true')
parser.add_argument('--print_freq', type=int, default=50)
parser.add_argument('--flip', type=float, default=0.5, help='probability of applying flip augmentation.')

args = parser.parse_args()

# 判断路径是否存在
if not os.path.exists(args.MODEL_PATH):
    os.makedirs(args.MODEL_PATH)
if not os.path.exists(args.log_path):
    os.makedirs(args.log_path)

min_loss = float('inf')
max_acc = 0.0
def main():
    global min_loss, max_acc, args

    # CUDA set
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    # torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    # 获取全量数据
    args.train = get_samples(args.root, phase='train')
    # args.val = get_samples(args.root, phase='validation')
    # args.test = get_samples(args.root, phase='test')
    # train_len = len(args.train)
    # val_len = len(args.val)
    # test_len = len(args.test)
    # print('train len is %d, val len is %d, test len is %d'%(train_len, val_len, test_len))
    print('train len is %d'%(len(args.train[0])))
    
    train_loader = torch.utils.data.DataLoader(
        CLSDataset(args, 'train'),
        batch_size=args.BATCH,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    # val_loader = torch.utils.data.DataLoader(
    #     CLSDataset(args, 'val'),
    #     batch_size=args.BATCH,
    #     shuffle=False,
    #     num_workers=args.num_workers,
    #     pin_memory=True
    # )
    # test_loader = torch.utils.data.DataLoader(
    #     CLSDataset(args, 'test'),
    #     batch_size=args.BATCH,
    #     shuffle=False,
    #     num_workers=args.num_workers,
    #     pin_memory=True
    # )

    # Build network
    print('Creating model: {}'.format(args.arch))
    if args.arch == 'resnet50':
        checkpoint_path = 'data/resnet50-19c8e357.pth'
    elif args.arch == 'se_resnext50_32x4d':
        checkpoint_path = 'data/se_resnext50_32x4d-a260b3a4.pth'
    elif args.arch == 'resnet101':
        checkpoint_path = ''
    elif args.arch == 'mobilenet_v2':
        checkpoint_path = 'data/mobilenet_v2.pth'
    else:
        raise Exception(f'Not such checkpoint path')
    # model = StrongNet(backbone=args.arch, num_class=args.num_class, checkpoint_path=checkpoint_path)
    # mobile net
    model = mobilenet_v2(pretrained=True)
    #checkpoint = torch.load(checkpoint_path)
    #model.load_state_dict(checkpoint)
    last_layer = 'classifier'
    setattr(model, last_layer, nn.Identity())

    # se_resnext50
    # model = se_resnext50_32x4d(pretrained="imagenet")
    # setattr(model, 'last_linear', nn.Identity())

    # torch.cuda.set_device(1)
    # model = torch.nn.DataParallel(model, device_ids=[0]).cuda()
    model = model.cuda()

    start_epoch = 0
    if args.resume:
        print('==> Load model from checkpoint..')
        checkpoint = torch.load(os.path.join(args.MODEL_PATH, '{}_checkpoint.pth.tar'.format(args.arch)))
        model.load_state_dict(checkpoint['state_dict'])
        start_epoch = checkpoint['epoch']
        args.lr = 0.001
        start_epoch = 31

    optimizer = torch.optim.Adam(model.parameters(), args.lr)
    # optimizer = torch.optim.AdamW(model.parameters(), args.lr)
    criterion = TripletLoss()

    time_stample = time.strftime("%Y-%m-%d-%H", time.localtime())
    log_name = '{}/{}_{}.txt'.format(args.log_path, args.arch, time_stample)
    log = open(log_name, 'a')

    # if args.test_phase:
    #     checkpoint = torch.load(os.path.join(args.MODEL_PATH, '{}_best_acc.pth.tar'.format(args.arch)))
    #     model.load_state_dict(checkpoint['state_dict'])
    #     loss, top1 = validate(test_loader, model, criterion, args, log)
    #     print('==> Test acc: {}'.format(top1))
    #     return
    min_loss = 1
    for epoch in range(start_epoch, args.EPOCHS):
        adjust_learning_rate(optimizer, epoch, args)

        loss = train(train_loader, model, criterion, optimizer, epoch, args, log)
        
        if loss < min_loss:
            #print(loss.avg)
            print('save the model!!')
            torch.save({'state_dict': model.state_dict()}, '%s/%s_%s_second_checkpoint.pth.tar' % (args.MODEL_PATH, args.arch, str(epoch)))
            min_loss =loss
        # evaluate on validation set
        # loss, top1 = validate(val_loader, model, criterion, args, log)
        # is_min = loss < min_loss
        # is_max = top1 > max_acc
        # if is_min:
        #     min_loss = loss
        # if is_max:
        #     max_acc = top1
        # out = '\nCurrent loss: %.5f, Minimum loss: %.5f, Maximum acc: %.5f\n' % (loss, min_loss, max_acc)
        # print(out)
        # log.write(out)
        # save_checkpoint({
        #     'epoch': epoch + 1,
        #     'arch': args.arch,
        #     'state_dict': model.state_dict(),
        #     'min_loss': min_loss,
        #     'max_acc': max_acc
        # }, is_min, is_max)
    log.close()


def train(train_loader, model, criterion, optimizer, epoch, args, log):
    losses = AverageMeter()
    loss_met = AverageMeter()
    loss_cls = AverageMeter()
    true_top1 = AverageMeter()
    # switch to train mode
    model.train()
    for i, (images, label) in enumerate(train_loader):
        images = images.cuda(non_blocking=True)
        # label = label.cuda(non_blocking=True)
        b, num, c, h, w = images.shape
        images = images.view(b * num, c, h, w)
        met_x = model(images) #[36,1280]
        
        met_x = met_x.view(b, num, -1)
        #print(met_x.shape)   #[12,3,1280]
        # true_prec1 = true_accuracy(cls_x, label)[0]
        # true_top1.update(true_prec1)
        loss = criterion(met_x)
        losses.update(loss)
        # loss_met.update(float(losses))
        # oss_cls.update(float(loss_info['cls_loss']))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % args.print_freq == 0:
            output = ('epoch: [{0}][{1}]/[{2}]\t lr: {lr:.5f}\t'
                      'Loss: {loss.avg:.4f}\t'
                      # 'loss_met: {loss_met.avg:.4f}\t'
                      # 'loss_cls: {loss_cls.avg:.4f}\t'
                      # 'Top1: ({true_top1.avg:.4f})'
                .format(
                epoch, i, len(train_loader), loss=losses, lr=optimizer.param_groups[-1]['lr'],
                loss_met=loss_met, loss_cls=loss_cls, true_top1=true_top1))
            log.write(output + '\n')
            print(output)
    return losses.avg.detach().cpu()


def validate(val_loader, model, criterion, args, log):
    losses = AverageMeter()
    loss_met = AverageMeter()
    loss_cls = AverageMeter()
    true_top1 = AverageMeter()
    # switch to val mode
    model.eval()
    with torch.no_grad():
        for i, (images, label) in enumerate(val_loader):
            images = images.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)

            met_x, cls_x = model(images)

            true_prec1 = true_accuracy(cls_x, label)[0]
            true_top1.update(true_prec1)
            loss, loss_info = criterion(met_x, cls_x, label)
            losses.update(loss)
            loss_met.update(float(loss_info['met_loss']))
            loss_cls.update(float(loss_info['cls_loss']))

            if i % args.print_freq == 0:
                output = ('Test: [{0}]/[{1}]\t'
                          'Loss: {loss.avg:.4f}\t'
                          'loss_met: {loss_met.avg:.4f}\t'
                          'loss_cls: {loss_cls.avg:.4f}\t'
                          'Top1: ({true_top1.avg:.4f})'
                    .format(i, len(val_loader), loss=losses, loss_met=loss_met, loss_cls=loss_cls, true_top1=true_top1))
                log.write(output + '\n')
                print(output)

    return losses.avg, true_top1.avg


def adjust_learning_rate(optimizer, epoch, args):
    if epoch == 100:
        lr = 0.0003
    else:
        lr = args.lr * (0.1 ** (epoch // 30))
    optimizer.param_groups[0]['lr'] = lr


def save_checkpoint(state, is_min, is_max, filename='checkpoint.pth.tar'):
    torch.save(state, '%s/%s_checkpoint.pth.tar' % (args.MODEL_PATH, args.arch))
    if is_min:
        print('save the best model!!!')
        shutil.copyfile('%s/%s_checkpoint.pth.tar' % (args.MODEL_PATH, args.arch),'%s/%s_best_loss.pth.tar' % (args.MODEL_PATH, args.arch))
    if is_max:
        print('save the best model!!!')
        shutil.copyfile('%s/%s_checkpoint.pth.tar' % (args.MODEL_PATH, args.arch),
                        '%s/%s_best_acc.pth.tar' % (args.MODEL_PATH, args.arch))


def true_accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_samples(root, phase='train'):
    sub_folders = sorted([os.path.join(root, f) for f in os.listdir(root)])
    data_list = []
    data_dict = {}
    for i, folder in enumerate(sub_folders):
        samples = sorted(glob.glob(folder + '/*'))
        #print(samples)
        data_list += [{'img_path': path, 'label': i} for path in samples]
        #print(data_list)
        data_dict[i] = samples
    return data_list, data_dict

if __name__ == '__main__':
    main()
