Building hcApex from source code on HPCC
--------------------------------------------------


# Create conda environment based on HPCC

## Step 1: install miniconda virtual environment
- Download and install miniconda package of verison py38/py310 on linux x86_64/arm64 platform.

- Configure pip
```
    pip config set global.index-url http://your_website_to_source/r/pypi/simple
    pip config set install.trusted-host your_website_to_source
```

- Configure channels
```
    conda config --add channels http://your_website_to_source/r/tsinghua-conda-pkgs/main/
    conda config --add channels http://your_website_to_source/r/tsinghua-conda-pkgs/free/
    conda config --add channels http://your_website_to_source/r/tsinghua-conda-cloud/conda-forge/
    conda config --add channels http://your_website_to_source/r/tsinghua-conda-cloud/msys2/
    conda config --add channels http://your_website_to_source/r/tsinghua-conda-cloud/pytorch
    conda config --set show_channel_urls yes
    conda config --show channels
    sed -i.bak '/- defaults/d' ~/.condarc
    conda config --remove channels defaults
```

## Step 2: create conda virtual environment
```
    conda install python=3.8.16
    conda create -n your_conda python=3.8.16
    conda activate your_conda
    pip config set global.index-url http://your_website_to_source/r/pypi/simple
    pip config set install.trusted-host your_website_to_source
```

## Step 3: install HPCC PyTorch
```
    pip install your_hpcc_torch.whl --force-reinstall
```

## Step 4: install other dependent packages
```
    pip install -r requirements.txt
```

## Step 5: set HPCC environment
```
    modify 'export HPCC_PATH=/your/hpcc/path' in hpcc_tools/hpcc_version_chip.txt
```

## Step 6：build hcApex
Build hcApex with the following command and the whl package will be in dist directory, and it is recommended to use a GCC version that is lower than or equal to 9.4.
```
    bash hpcc_tools/build_and_run.sh --py_setup_cmd "bdist_wheel --cpp_ext --cuda_ext"
```

## Step 7：install hcApex whl package
```
    pip install dist/apex-0.1*.whl
```
