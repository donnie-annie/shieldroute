import argparse
import os
import tarfile
import urllib.request


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
RAW_DIR = os.path.join(MACRO_ROOT, 'data', 'trace_driven', 'raw')

SOURCES = {
    'sndlib_abilene_native': {
        'url': 'https://sndlib.put.poznan.pl/download/directed-abilene-zhang-5min-over-6months-ALL-native.tgz',
        'path': os.path.join(RAW_DIR, 'abilene', 'sndlib_abilene_native.tgz'),
        'note': 'SNDlib Abilene directed native dynamic demand archive.',
    },
    'sndlib_geant_native': {
        'url': 'https://sndlib.put.poznan.pl/download/directed-geant-uhlig-15min-over-4months-ALL-native.tgz',
        'path': os.path.join(RAW_DIR, 'geant', 'sndlib_geant_native.tgz'),
        'note': 'SNDlib GEANT Uhlig 15-min over 4 months directed native dynamic demand archive.',
    },
    'abilene_tm_all': {
        'url': 'https://www.cs.utexas.edu/~yzhang/research/AbileneTM/AbileneTM-all.tar',
        'path': os.path.join(RAW_DIR, 'abilene', 'AbileneTM-all.tar'),
        'note': 'Public Abilene traffic matrix archive used by several TE papers.',
    },
    'alibaba_batch_task_v2018': {
        'url': 'http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/batch_task.tar.gz',
        'path': os.path.join(RAW_DIR, 'alibaba', 'batch_task.tar.gz'),
        'note': 'Alibaba cluster-trace-v2018 batch_task archive.',
    },
    'alibaba_batch_instance_v2018': {
        'url': 'http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/batch_instance.tar.gz',
        'path': os.path.join(RAW_DIR, 'alibaba', 'batch_instance.tar.gz'),
        'note': 'Alibaba cluster-trace-v2018 batch_instance archive.',
    },
    'azure_functions_2019': {
        'url': 'https://azurepublicdatasettraces.blob.core.windows.net/azurepublicdatasetv2/azurefunctions_dataset2019/azurefunctions-dataset2019.tar.xz',
        'path': os.path.join(RAW_DIR, 'azure', 'azurefunctions-dataset2019.tar.xz'),
        'note': 'Azure Functions Trace 2019 archive.',
    },
}


def should_validate_archive(path):
    return path.endswith(('.tgz', '.tar.gz', '.tar.xz', '.tar'))


def validate_download(path):
    if not should_validate_archive(path):
        return
    if not tarfile.is_tarfile(path):
        size = os.path.getsize(path) if os.path.exists(path) else 0
        raise RuntimeError(
            f'Downloaded file is not a valid tar archive: {path} ({size} bytes). '
            'The server may have returned an HTML redirect/error page.'
        )


def download(name, force=False):
    spec = SOURCES[name]
    target = spec['path']
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target) and not force:
        try:
            validate_download(target)
            print(f'Skip existing {target}')
            return target
        except RuntimeError as exc:
            print(f'Existing file failed validation and will be re-downloaded: {exc}')
    print(f"Downloading {name}: {spec['url']}")
    urllib.request.urlretrieve(spec['url'], target)
    validate_download(target)
    print(f'Saved {target}')
    return target


def list_sources():
    for name, spec in SOURCES.items():
        print(f"{name}\n  url: {spec['url']}\n  path: {spec['path']}\n  note: {spec['note']}")


def main():
    parser = argparse.ArgumentParser(description='Download public trace-source archives for trace-driven CPN evaluation.')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--source', action='append', default=[],
                        help='Source key to download. Use multiple times or "all".')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    if args.list or not args.source:
        list_sources()
        if not args.source:
            return

    sources = list(SOURCES) if 'all' in args.source else args.source
    for name in sources:
        if name not in SOURCES:
            raise ValueError(f'Unknown source {name}. Run --list for options.')
        download(name, force=args.force)


if __name__ == '__main__':
    main()
