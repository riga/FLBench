#!/usr/bin/env bash

# Minimal setup performing environment checks and defining environment variables.
#
# Requirements:
#   Expects Python 3.13 or greater, and that dependencies are installed via:
#   > pip install -e .
#
# Environment variables:
#   - FLB_DIR: Will be set to the directory of the repository.
#   - FLB_DATA_DIR: General data directory. Defaults to "FLB_DIR/data". Used to define defaults for the variables
#       FLB_CAMELYON_DIR and FLB_OUTPUT_DIR.
#   - FLB_CAMELYON_DIR: Directory for the Camelyon dataset. Defaults to "FLB_DATA_DIR/camelyon17".
#   - FLB_OUTPUT_DIR: Directory for output data such as model checkpoints or plots. Defaults to "FLB_DATA_DIR/output".

_setup() {
    # shell and location detection
    local shell_is_zsh="$( [ -z "${ZSH_VERSION}" ] && echo "false" || echo "true" )"
    local this_file="$( ${shell_is_zsh} && echo "${(%):-%x}" || echo "${BASH_SOURCE[0]}" )"
    local this_dir="$( cd "$( dirname "${this_file}" )" && pwd )"

    # zsh options for the scope of this script
    if ${shell_is_zsh}; then
        emulate -L bash
        setopt globdots
    fi

    # global variables
    export FLB_DIR="${this_dir}"
    export FLB_DATA_DIR="${FLB_DATA_DIR:-${FLB_DIR}/data}"
    export FLB_CAMELYON_DIR="${FLB_CAMELYON_DIR:-${FLB_DATA_DIR}/camelyon17}"
    export FLB_OUTPUT_DIR="${FLB_OUTPUT_DIR:-${FLB_DATA_DIR}/output}"

    # external defaults
    export FLWR_HOME="${FLWR_HOME:-${FLB_DIR}/flwr}"
    export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
    export VIRTUAL_ENV_DISABLE_PROMPT="${VIRTUAL_ENV_DISABLE_PROMPT:-1}"
}

# entry point
_setup "$@"
