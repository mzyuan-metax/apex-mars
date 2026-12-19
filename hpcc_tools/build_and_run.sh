#!/bin/bash
set -x

function usage() {
    echo
    echo "Usage: $(basename $0) [options ...]"
    echo
    echo "Options:"
    echo " --hpcc_tools_path <hpcc_tools_path>"
    echo " --pytorch_wheel_path <pytorch_wheel_path>"
    echo " --apex_wheel_path <apex_wheel_path>"
    echo " --conda_env_python_version <conda_env_python_version>"
    echo " --platform. Default: hpcc"
    echo " --remove_cache. Default: 0"
    echo " --hpcc_version. <hpcc_version>"
    echo " --build_type. <release|debug>. Default: debug"
    echo " --install_pytorch. Default: 0"
    echo " --enable_ninja. Default: 0"
    echo " --set_max_jobs. Default: 0"
    echo " --enable_coding_style_check. Default: 0"
    echo " --create_conda_env. Default: 0"
    echo " --clean_conda_env. Default: 0"
    echo " --py_setup_cmd. <install|bdist_wheel>. Default: install"
    echo " --run_test= <''|checkin|daily|weekly>. Default: ''"
    echo " --skip_build. Default: 0"
    echo " --verbose. Default: 0"
    return 0
}

function err_msg() {
    echo "Error when parsing args. Abort"
}

apex_path="$(cd $(dirname $0);pwd)/../"
hpcc_tools_path="${apex_path}/hpcc_tools/"
pytorch_wheel_path="${HPCC_PATH}/wheel/"
apex_wheel_path=""
conda_env_python_version=""
platform="hpcc"
remove_cache=0
hpcc_version=""
build_type="debug"
install_pytorch=0
enable_ninja=1
set_max_jobs=0
enable_coding_style_check=0
create_conda_env=0
clean_conda_env=0
py_setup_cmd="install"
run_test=""
skip_build=0
enable_verbose=0

function print_info() {
    echo -e "====== CONFIG ======"
    echo -e "\thpcc_tools_path: ${hpcc_tools_path}"
    echo -e "\tpytorch_wheel_path: ${pytorch_wheel_path}"
    echo -e "\tapex_wheel_path: ${apex_wheel_path}"
    echo -e "\tconda_env_python_version: ${conda_env_python_version}"
    echo -e "\tplatform: ${platform}"
    echo -e "\tremove_cache: ${remove_cache}"
    echo -e "\thpcc_version: ${hpcc_version}"
    echo -e "\tbuild_type: ${build_type}"
    echo -e "\tinstall_pytorch: ${install_pytorch}"
    echo -e "\tenable_ninja: ${enable_ninja}"
    echo -e "\tset_max_jobs: ${set_max_jobs}"
    echo -e "\tenable_coding_style_check: ${enable_coding_style_check}"
    echo -e "\tcreate_conda_env: ${create_conda_env}"
    echo -e "\tclean_conda_env: ${clean_conda_env}"
    echo -e "\tpy_setup_cmd: ${py_setup_cmd}"
    echo -e "\trun_test: ${run_test}"
    echo -e "\tskip_build: ${skip_build}"
    echo -e "\tverbose: ${verbose}"
    echo -e "====== CONFIG ======"
}

function clone_and_enter_conda_env() {
    local conda_root="$(dirname $(which conda))/../"
    local conda=$(which conda)
    local dst_env_name=$1
    local src_env_name=$2
    ${conda} remove -n ${dst_env_name} --all -y
    ${conda} create -n ${dst_env_name} --clone ${src_env_name}
    source ${conda_root}/bin/activate ${dst_env_name}
}

function recreate_and_enter_conda_env() {
    local conda_root="$(dirname $(which conda))/../"
    local conda=$(which conda)
    local dst_env_name=$1
    local python_version=$2
    ${conda} remove -n ${dst_env_name} --all -y
    ${conda} create -n ${dst_env_name} python=${python_version} -y
    source ${conda_root}/bin/activate ${dst_env_name}
}

function enter_conda_env() {
    local conda_root="$(dirname $(which conda))/../"
    local dst_env_name=$1
    source ${conda_root}/bin/activate ${dst_env_name}
}

function leave_conda_env() {
    local conda_root="$(dirname $(which conda))/../"
    source ${conda_root}/bin/deactivate
}

function clean_conda_env() {
    local conda_root="$(dirname $(which conda))/../"
    local conda=$(which conda)
    local env_name=$1
    ${conda} remove -n ${env_name} --all -y
}

while [ -n "$1" ]; do
    case "$1" in
        --hpcc_tools_path)
            hpcc_tools_path="$2"
            shift 2
            ;;
        --pytorch_wheel_path)
            pytorch_wheel_path="$2"
            shift 2
            ;;
        --apex_wheel_path)
            apex_wheel_path="$2"
            shift 2
            ;;
        --conda_env_python_version)
            conda_env_python_version="$2"
            shift 2
            ;;
        --platform)
            platform="$2"
            shift 2
            ;;
        --remove_cache)
            remove_cache=1
            shift 1
            ;;
        --hpcc_version)
            hpcc_version="$2"
            shift 2
            ;;
        --build_type)
            build_type="$2"
            shift 2
            ;;
        --install_pytorch)
            install_pytorch=1
            shift 1
            ;;
        --enable_ninja)
            enable_ninja=1
            shift 1
            ;;
        --set_max_jobs)
            set_max_jobs=$2
            shift 2
            ;;
        --enable_coding_style_check)
            enable_coding_style_check=1
            shift 1
            ;;
        --create_conda_env)
            create_conda_env=1
            shift 1
            ;;
        --clean_conda_env)
            clean_conda_env=1
            shift 1
            ;;
        --py_setup_cmd)
            py_setup_cmd="$2"
            shift 2
            ;;
        --run_test)
            run_test="$2"
            shift 2
            ;;
        --skip_build)
            skip_build=1
            shift 1
            ;;
        --verbose)
            enable_verbose=1
            shift 1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err_msg
            usage
            exit 1
            ;;
   esac
done

if [[ -e /.dockerenv ]]; then
    export HOME=/tmp/$USER
    create_conda_env=0
    clean_conda_env=0
fi

if [[ ${enable_verbose} != 0 ]]; then
    set -x
fi

export PATH="${PATH}:${HOME}/anaconda3/condabin/"
env

if [[ ${create_conda_env} == 1 ]]; then
  conda_env_dst_name="apex_test-tmp$(date +%s%6N)"
  conda_env_src_name="pytorch-test-base"
  echo "Using conda dst env: ${conda_env_dst_name}"
fi

print_info

# check environment 
if [[ ${create_conda_env} == 1 ]]; then
    export PYTHONNOUSERSITE=1
    if [[ $(which conda) == "" ]]; then
        echo "Conda environment must be installed."
        exit 1
    fi
    if [[ ${conda_env_src_name} != "" && ${conda_env_python_version} == "" ]]; then
        clone_and_enter_conda_env ${conda_env_dst_name} ${conda_env_src_name}
    elif [[ ${conda_env_src_name} == "" && ${conda_env_python_version} == "" ]]; then
        enter_conda_env ${conda_env_dst_name}
    else  # // ${conda_env_dst_python_version} != ""
        recreate_and_enter_conda_env ${conda_env_dst_name} ${conda_env_python_version}
    fi
fi

# install
pip install -r ${apex_path}/requirements.txt
if [[ ${install_pytorch} == 1 ]]; then
    if [[ ${conda_env_python_version} == "3.8"* ]]; then
        pip install ${pytorch_wheel_path}/torch-2.0.0*-cp38-cp38-*.whl
    elif [[ ${conda_env_python_version} == "3.6"* ]]; then
        pip install ${pytorch_wheel_path}/torch-2.0.0*-cp36-cp36m-*.whl
    elif [[ ${conda_env_python_version} == "3.10"* ]]; then
        pip install ${pytorch_wheel_path}/torch-2.0.0*-cp310-cp310-*.whl
    else
        pip install ${pytorch_wheel_path}/torch-2.0.0*.whl
    fi
fi
if [[ ${hpcc_tools_path} != "" ]]; then
    source ${hpcc_tools_path}/hpcc_version_chip.txt
    source ${hpcc_tools_path}/env/env_build.sh
else
    export PYTORCH_HPCC_PATH=${pytorch_wheel_path}/../
    export HPCC_PATH=${PYTORCH_HPCC_PATH}
    export PATH=${HPCC_PATH}/tools/cu-bridge/tools:${PATH}
    export HPCC_CLANG_PATH=${HPCC_PATH}/htgpu_llvm/bin
    export LD_LIBRARY_PATH=${HPCC_PATH}/htgpu_llvm/lib:${HPCC_PATH}/lib:${LD_LIBRARY_PATH}
fi

export APEX_TORCH_LOCATION=`pip show torch | grep Location | awk  '{print $2}'`/torch

# remove cache
cd ${apex_path}
if [[ ${remove_cache} != 0 ]]; then
    python setup.py clean
fi

# build apex
if [[ ${skip_build} == 0 ]]; then
    cd ${apex_path}
    if [[ ${build_type} == "debug" ]]; then
        export DEBUG=1
    fi
    if [[ ${enable_ninja} == 1 ]]; then
        export USE_NINJA=1
        if [[ ${set_max_jobs} != 0 ]]; then
            export MAX_JOBS=${set_max_jobs}
        fi
    else
        export USE_NINJA=0
    fi
    if [[ ${hpcc_version} != "" ]]; then
        export APEX_BUILD_HPCC_VERSION=${hpcc_version}
    fi
    python setup.py ${py_setup_cmd}
    ret=$?
    if [[ ${ret} != 0 ]]; then
        echo "Failed to build apex!"
        cd ${apex_path}
        if [[ ${remove_cache} != 0 ]]; then
            python setup.py clean
        fi
        if [[ ${clean_conda_env} == 1 ]]; then
            leave_conda_env
            clean_conda_env ${conda_env_dst_name}
        fi
        exit ${ret}
    fi
    if [[ ${py_setup_cmd} == *"bdist_wheel"* ]]; then
        if [[ ${conda_env_python_version} == "3.8"* ]]; then
            if [[ ${hpcc_tools_path} == "" ]]; then
                cp -rf ${apex_path}/dist/apex-0.1+*-cp38-cp38-*.whl ${pytorch_wheel_path}
            fi
        elif [[ ${conda_env_python_version} == "3.6"* ]]; then
            if [[ ${hpcc_tools_path} == "" ]]; then
                cp -rf ${apex_path}/dist/apex-0.1+*-cp36-cp36m-*.whl ${pytorch_wheel_path}
            fi
        elif [[ ${conda_env_python_version} == "3.10"* ]]; then
            if [[ ${hpcc_tools_path} == "" ]]; then
                cp -rf ${apex_path}/dist/apex-0.1+*-cp310-cp310-*.whl ${pytorch_wheel_path}
            fi
        else
            if [[ ${hpcc_tools_path} == "" ]]; then
                cp -rf ${apex_path}/dist/apex-0.1*.whl ${pytorch_wheel_path}
            fi
        fi
    fi
fi

# run apex test
if [[ ${run_test} != "" ]]; then
    # pip install -r ${apex_path}/requirements-test.txt
    if [[ ${py_setup_cmd} == *"bdist_wheel"* ]]; then
        if [[ ${conda_env_python_version} == "3.8"* ]]; then
            pip install ${apex_path}/dist/apex-0.1*-cp38-cp38-*.whl
        elif [[ ${conda_env_python_version} == "3.6"* ]]; then
            pip install ${apex_path}/dist/apex-0.1*-cp36-cp36m-*.whl
        elif [[ ${conda_env_python_version} == "3.10"* ]]; then
            pip install ${apex_path}/dist/apex-0.1*-cp310-cp310-*.whl
        else
            pip install ${apex_path}/dist/apex-0.1+*.whl
        fi
    fi
    cd ${apex_path}
    source ./hpcc_tools/hpcc_version_chip.txt
    source ./hpcc_tools/env/env_build.sh
    XML_PATH=${apex_path}/test_report/xmls
    rm -rf ${XML_PATH}
    test_list=""
    # test_list="${test_list} ${apex_path}/tests/distributed/DDP/ddp_race_condition_test.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/amp_master_params/amp_master_params.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/amp_master_params/compare.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/synced_batchnorm/two_gpu_unit_test.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/synced_batchnorm/test_groups.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/synced_batchnorm/two_gpu_test_different_batch_size.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/synced_batchnorm/python_single_gpu_unit_test.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/synced_batchnorm/test_batchnorm1d.py"
    # test_list="${test_list} ${apex_path}/tests/distributed/synced_batchnorm/single_gpu_unit_test.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_cache.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_basic_casts.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_add_param_group.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_fused_sgd.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_checkpointing.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_multi_tensor_scale.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_promotion.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_multi_tensor_unscale_l2norm.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_multi_tensor_l2norm.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_update_scale_hysteresis.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_rnn.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_multi_tensor_axpby.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_multiple_models_optimizers_losses.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_amp/test_larc.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_fp16util/test_fp16util.py"
    test_list="${test_list} ${apex_path}/tests/L0/run_fused_layer_norm/test_fused_layer_norm.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_deprecated/test_deprecated_warning.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_mlp/test_mlp.py"
    test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_fused_rope.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_gpt_minimal.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_pipeline_parallel_fwd_bwd.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_layers.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_cross_entropy.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_batch_sampler.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_microbatches.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_mapping.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_data.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_bert_minimal.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_parallel_state.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_dynamic_batchsize.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_p2p_comm.py"
    test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_fused_softmax.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_transformer_utils.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/gpt_scaling_test.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_transformer/test_random.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_test.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_optimizers/test_lamb.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_optimizers/test_adam.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_optimizers/test_fused_optimizer.py"
    # test_list="${test_list} ${apex_path}/tests/L0/run_optimizers/test_fused_novograd.py"
    # test_list="${test_list} ${apex_path}/tests/L1/transformer/pipeline_parallel_fwd_bwd_ucc_async.py"

    pytest -x -W ignore --durations=0 ${test_list} --junit-xml=${XML_PATH}/test_apex_ops.xml
    ret=$?
    if [[ ${ret} != 0 ]]; then
        echo "Failed to run apex test!"
    fi
fi

# clean
cd ${apex_path}
if [[ ${remove_cache} != 0 ]]; then
    python setup.py clean
fi
if [[ ${clean_conda_env} == 1 ]]; then
    leave_conda_env
    clean_conda_env ${conda_env_dst_name}
fi

exit ${ret}
