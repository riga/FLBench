#!/usr/bin/env bash

# Creates a self-signed CA and a SuperLink certificate signed by it.
# The SuperLink is reached as "superlink" and as localhost (obviously) from the host.

action() {
    local shell_is_zsh=$( [ -z "${ZSH_VERSION}" ] && echo "false" || echo "true" )
    local this_file="$( ${shell_is_zsh} && echo "${(%):-%x}" || echo "${BASH_SOURCE[0]}" )"
    local this_dir="$( cd "$( dirname "${this_file}" )" && pwd )"

    # validity and subject alternative names
    local days="365"
    local san="subjectAltName=DNS:superlink,DNS:localhost,IP:127.0.0.1"

    (
        cd "${this_dir}" || exit 1
        set -e

        # create a self-signed CA
        openssl req \
            -x509 \
            -newkey rsa:4096 \
            -nodes \
            -days "${days}" \
            -subj "/CN=flbench-ca" \
            -keyout ca.key \
            -out ca.crt

        # superlink key and certificate
        openssl req \
            -newkey rsa:4096 \
            -nodes \
            -subj "/CN=superlink" \
            -keyout server.key \
            -out server.csr
        printf '%s\n' "${san}" > server.ext
        openssl x509 \
            -req \
            -days "${days}" \
            -in server.csr \
            -CA ca.crt \
            -CAkey ca.key \
            -CAcreateserial \
            -extfile server.ext \
            -out server.pem

        # u-r permission
        chmod 600 ca.key server.key

        # cleanup
        rm -f server.csr server.ext ca.srl
    ) || return "$?"

    echo "created certificates in ${this_dir}"
}

action "$@"
