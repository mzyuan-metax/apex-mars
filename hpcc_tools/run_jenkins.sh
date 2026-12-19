#!/bin/bash
set -e

function help() {
    echo "Usage: bash run_jenkins.sh [checkin|daily|weekly]"
    echo -e "\tBuild project and run tests."
}

apex_path="$(cd $(dirname $0);pwd)/../"
hpcc_tools_path="${apex_path}/hpcc_tools/"
source ${hpcc_tools_path}/hpcc_version_chip.txt
source ${hpcc_tools_path}/env/env_build.sh
pytorch_wheel_path="${HPCC_PATH}/wheel/"
cd ${apex_path}

function run_checkin_test() {
    bash ./hpcc_tools/build_and_run.sh                      \
        --hpcc_tools_path ${hpcc_tools_path}                \
        --pytorch_wheel_path ${pytorch_wheel_path}          \
        --conda_env_python_version "3.8.16"                 \
        --platform "hpcc"                                   \
        --remove_cache                                      \
        --build_type "release"                              \
        --install_pytorch                                   \
        --enable_coding_style_check                         \
        --create_conda_env                                  \
        --clean_conda_env                                   \
        --py_setup_cmd "bdist_wheel --cpp_ext --cuda_ext"                        \
        --run_test "checkin"                                \
        --enable_ninja                                      \
        --verbose
    return $?
}

function run_daily_test() {
    bash ./hpcc_tools/build_and_run.sh                      \
        --hpcc_tools_path ${hpcc_tools_path}                \
        --pytorch_wheel_path ${pytorch_wheel_path}          \
        --conda_env_python_version "3.8.16"                 \
        --platform "hpcc"                                   \
        --remove_cache                                      \
        --build_type "release"                              \
        --install_pytorch                                   \
        --enable_coding_style_check                         \
        --create_conda_env                                  \
        --clean_conda_env                                   \
        --py_setup_cmd "bdist_wheel --cpp_ext --cuda_ext"                        \
        --run_test "daily"                                  \
        --enable_ninja                                      \
        --verbose
    return $?
}

function run_weekly_test() {
    bash ./hpcc_tools/build_and_run.sh                      \
        --hpcc_tools_path ${hpcc_tools_path}                \
        --pytorch_wheel_path ${pytorch_wheel_path}          \
        --conda_env_python_version "3.8.16"                 \
        --platform "hpcc"                                   \
        --remove_cache                                      \
        --build_type "release"                              \
        --install_pytorch                                   \
        --enable_coding_style_check                         \
        --create_conda_env                                  \
        --clean_conda_env                                   \
        --py_setup_cmd "bdist_wheel --cpp_ext --cuda_ext"                        \
        --run_test "weekly"                                 \
        --enable_ninja                                      \
        --verbose
    return $?
}

case $1 in
    checkin)
        run_checkin_test
        exit $?
        ;;
    nightly)
        run_daily_test
        exit $?
        ;;
    weekly)
        run_weekly_test
        exit $?
        ;;
    -h | --help | *)
        help
        exit 1
        ;;
esac
