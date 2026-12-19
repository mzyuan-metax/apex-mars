#PROJECT_DEPS := hcApex
PROJECT_DEPS :=

hcApex:PRIVATE_BUILD_DIR :=$(TARGET_BUILD_DIR)/framework/hcApex
hcApex:PRIVATE_MK_FILE := $(abspath $(lastword $(MAKEFILE_LIST)))
hcApex:PRIVATE_MK_PATH := $(patsubst %/, %, $(dir $(PRIVATE_MK_FILE)))
hcApex:PRIVATE_PYTORCH_HPCC_COMPILER_PATH := $(if $(HPCC_CLANG_PATH),$(HPCC_CLANG_PATH),"")
hcApex:PYTHON_VERSION ?= 3.8.16
hcApex: $(PROJECT_DEPS)
	echo "DEFAULT_INSTALL_DIR: "$(DEFAULT_INSTALL_DIR)
	echo "TARGET_BUILD_DIR: "$(TARGET_BUILD_DIR)
	echo "PRIVATE_BUILD_DIR: "$(PRIVATE_BUILD_DIR)
	echo "PRIVATE_MK_PATH: "$(PRIVATE_MK_PATH)
	echo "HPCC_CLANG_PATH: "$(HPCC_CLANG_PATH)
	echo "HPCC_VERSION: "$(HPCC_VERSION)
	echo "BUILD_TYPE: "$(BUILD_TYPE)
	echo "NUM_JOB: "$(NUM_JOB)
	echo "PRIVATE_PYTORCH_HPCC_COMPILER_PATH: "$(PRIVATE_PYTORCH_HPCC_COMPILER_PATH)
	echo "PYTHON_VERSION: "$(PYTHON_VERSION)

	mkdir -p $(DEFAULT_INSTALL_DIR)/wheel/

	bash $(PRIVATE_MK_PATH)/hpcc_tools/build_and_run.sh             \
		--hpcc_tools_path ""                                    \
		--pytorch_wheel_path $(DEFAULT_INSTALL_DIR)/wheel/      \
		--conda_env_python_version $(PYTHON_VERSION)            \
		--platform "hpcc"                                       \
		--remove_cache                                          \
		--hpcc_version "$(HPCC_VERSION)"                        \
		--build_type "$(BUILD_TYPE)"                            \
		--set_max_jobs "$(NUM_JOB)"                             \
		--install_pytorch                                       \
		--create_conda_env                                      \
		--clean_conda_env                                       \
		--py_setup_cmd "bdist_wheel --cpp_ext --cuda_ext"                            \
		--verbose

	mkdir -p $(DEFAULT_INSTALL_DIR)/test/acl/bin/apex/
	cp -rf $(PRIVATE_MK_PATH)/tests $(DEFAULT_INSTALL_DIR)/test/acl/bin/apex/

hcApex-clean:PRIVATE_BUILD_DIR :=$(TARGET_BUILD_DIR)/framework/hcApex
hcApex-clean:PRIVATE_MK_FILE := $(abspath $(lastword $(MAKEFILE_LIST)))
hcApex-clean:PRIVATE_MK_PATH := $(patsubst %/, %, $(dir $(PRIVATE_MK_FILE)))
hcApex-clean:
	bash $(PRIVATE_MK_PATH)/hpcc_tools/build_and_run.sh             \
		--remove_cache                                          \
		--skip_build                                            \
		--verbose
