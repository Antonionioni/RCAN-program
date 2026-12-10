from importlib import import_module

try:
    from dataloader import MSDataLoader
    _USE_LEGACY_DATALOADER = True
except ImportError:
    from torch.utils.data import DataLoader
    _USE_LEGACY_DATALOADER = False

    class MSDataLoader(DataLoader):
        def __init__(
            self, args, dataset, batch_size=1, shuffle=False,
            sampler=None, batch_sampler=None, collate_fn=None,
            pin_memory=False, drop_last=False, timeout=0,
            worker_init_fn=None
        ):
            super(MSDataLoader, self).__init__(
                dataset, batch_size=batch_size, shuffle=shuffle,
                sampler=sampler, batch_sampler=batch_sampler,
                num_workers=0, collate_fn=collate_fn,
                pin_memory=pin_memory, drop_last=drop_last,
                timeout=timeout, worker_init_fn=worker_init_fn
            )

from torch.utils.data.dataloader import default_collate

def _collate_with_scale(batch):
    samples = default_collate(batch)
    if isinstance(samples, tuple):
        samples = list(samples)
    samples.append(0)
    return samples

class Data:
    def __init__(self, args):
        kwargs = {}
        if not args.cpu:
            kwargs['collate_fn'] = default_collate if _USE_LEGACY_DATALOADER else _collate_with_scale
            kwargs['pin_memory'] = True
        else:
            kwargs['collate_fn'] = default_collate if _USE_LEGACY_DATALOADER else _collate_with_scale
            kwargs['pin_memory'] = False

        self.loader_train = None
        if not args.test_only:
            module_train = import_module('data.' + args.data_train.lower())
            trainset = getattr(module_train, args.data_train)(args)
            self.loader_train = MSDataLoader(
                args,
                trainset,
                batch_size=args.batch_size,
                shuffle=True,
                **kwargs
            )

        if args.data_test in ['Set5', 'Set14', 'B100', 'Urban100']:
            if not args.benchmark_noise:
                module_test = import_module('data.benchmark')
                testset = getattr(module_test, 'Benchmark')(args, train=False)
            else:
                module_test = import_module('data.benchmark_noise')
                testset = getattr(module_test, 'BenchmarkNoise')(
                    args,
                    train=False
                )

        else:
            module_test = import_module('data.' +  args.data_test.lower())
            testset = getattr(module_test, args.data_test)(args, train=False)

        self.loader_test = MSDataLoader(
            args,
            testset,
            batch_size=1,
            shuffle=False,
            **kwargs
        )
