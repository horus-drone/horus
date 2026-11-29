#!/usr/bin/env bash
# Shape the IPv4 MCP port on loopback, or a dedicated commander↔MCP interface with IFB.
# Never apply either mode to an interface carrying MAVLink.
#
# Port mode example: sudo scripts/netem.sh port-up 8000 --up 1s --down 1s

set -euo pipefail

usage() {
    printf 'Usage: %s up <interface> [delay] [loss]\n       %s down <interface>\n' "$0" "$0" >&2
    printf 'Defaults for up: delay=500ms, loss=0%%. Both directions receive the same netem settings.\n' >&2
    printf '       %s port-up <port> --up DELAY --down DELAY [--loss PCT | --gemodel P R 1-H 1-K] [--seed N] [--limit N]\n' "$0" >&2
    printf '       %s port-cut <port> | port-restore <port> | port-down | port-show\n' "$0" >&2
}

port_error() {
    printf 'netem: %s\n' "$*" >&2
    exit 2
}

port_number() {
    [[ $1 =~ ^[1-9][0-9]{0,4}$ ]] && (( $1 <= 65535 )) || port_error "invalid port: $1"
    case "$1" in
        5760|5762|5763|14550|14551|9002|9003|5600|5610|5612|5613|5614|8100|14600)
            port_error "port $1 is reserved: shape the MCP port, never MAVLink or simulator/video ports"
            ;;
    esac
}

port_percent() {
    local value=${1%%%}
    [[ $value =~ ^([0-9]{1,3})([.][0-9]+)?$ ]] || port_error "invalid loss percentage: $1"
    local whole=${BASH_REMATCH[1]} fraction=${BASH_REMATCH[2]}
    (( 10#$whole < 100 )) || [[ $whole == 100 && $fraction != *[1-9]* ]] \
        || port_error "loss percentage out of range: $1"
}

port_options() {
    # Populate the port_main locals. These exact arguments are also saved for port-restore.
    while (( $# )); do
        case "$1" in
            --up|--down)
                [[ ${2:-} =~ ^[0-9]+([.][0-9]+)?(ns|us|ms|s|nsec|usec|msec|sec)?$ ]] \
                    || port_error "invalid delay for $1"
                if [[ $1 == --up ]]; then
                    [[ -z $up ]] || port_error "duplicate --up"
                    up=$2
                else
                    [[ -z $down ]] || port_error "duplicate --down"
                    down=$2
                fi
                shift 2
                ;;
            --loss|--gemodel)
                (( ${#loss[@]} == 0 )) || port_error "use only one loss model"
                if [[ $1 == --loss ]]; then
                    port_percent "${2:-}"
                    loss=(loss "$2")
                    shift 2
                else
                    (( $# >= 5 )) || port_error "--gemodel requires four loss percentages"
                    for value in "${@:2:4}"; do port_percent "$value"; done
                    loss=(loss gemodel "${@:2:4}")
                    shift 5
                fi
                ;;
            --seed)
                [[ -z $seed ]] || port_error "duplicate --seed"
                [[ ${2:-} =~ ^(0|[1-9][0-9]{0,19})$ ]] \
                    && { (( ${#2} < 20 )) || [[ $2 < 18446744073709551616 ]]; } \
                    || port_error "invalid seed"
                seed=$2
                shift 2
                ;;
            --limit)
                [[ -z $limit ]] || port_error "duplicate --limit"
                [[ ${2:-} =~ ^[1-9][0-9]{0,9}$ ]] && (( $2 <= 4294967295 )) \
                    || port_error "invalid packet limit"
                limit=$2
                shift 2
                ;;
            *) port_error "unexpected port-up option: $1" ;;
        esac
    done
    [[ -n $up && -n $down ]] || port_error "port-up requires --up and --down"
    limit=${limit:-10000}
}

port_leaves() {
    local -a uplink=(tc qdisc replace dev lo parent 1:1 handle 10: netem limit "$limit" delay "$up" "$@")
    local -a downlink=(tc qdisc replace dev lo parent 1:2 handle 20: netem limit "$limit" delay "$down" "$@")
    if [[ -n $seed ]]; then
        local help output qdiscs
        help="$(tc qdisc add dev lo root netem help 2>&1 || true)"
        if [[ $help == *'seed SEED'* ]]; then
            if output="$("${uplink[@]}" seed "$seed" 2>&1 && "${downlink[@]}" seed "$seed" 2>&1)"; then
                qdiscs="$(tc qdisc show dev lo)" || return
                # Older kernels may silently ignore an unrecognized netlink attribute.
                if ! grep -Eq "^qdisc netem 10: .* seed ${seed}([[:space:]]|$)" <<<"$qdiscs" ||
                   ! grep -Eq "^qdisc netem 20: .* seed ${seed}([[:space:]]|$)" <<<"$qdiscs"; then
                    printf 'netem: seed unavailable in the kernel; shaping without a configured seed\n' >&2
                fi
                return 0
            fi
        fi
        printf 'netem: seed unavailable; trying unseeded shaping%s\n' "${output:+: $output}" >&2
    fi
    "${uplink[@]}" && "${downlink[@]}"
}

port_install() {
    port_leaves "${loss[@]}" &&
    tc filter replace dev lo parent 1: protocol ip prio 1 u32 match ip dport "$port" 0xffff flowid 1:1 &&
    tc filter replace dev lo parent 1: protocol ip prio 2 u32 match ip sport "$port" 0xffff flowid 1:2
}

port_main() {
    local action=$1 port= up= down= seed= limit= value
    local -a loss=() saved=()
    local state=/run/horus-netem
    local root owned=false LC_ALL=C
    export LC_ALL
    shift
    case "$action" in
        port-up|port-cut|port-restore)
            port_number "${1:-}"
            port=$1
            shift
            if [[ $action == port-up ]]; then
                port_options "$@"
            else
                (( $# == 0 )) || port_error "$action accepts only a port"
            fi
            ;;
        port-down|port-show) (( $# == 0 )) || port_error "$action accepts no arguments" ;;
        *) usage; exit 2 ;;
    esac
    command -v tc >/dev/null || port_error "required command tc was not found"
    if [[ $action == port-show ]]; then
        exec tc -s -j qdisc show dev lo
    fi

    (( EUID == 0 )) || port_error "$action needs root"
    install -d -o root -g root -m 0700 "$state"
    exec 9>"$state/lock"
    flock -x 9
    root="$(tc qdisc show dev lo root)"
    if [[ $root == 'qdisc prio 1: root '* && -f $state/settings ]]; then
        owned=true
    elif [[ -n $root && $root != 'qdisc noqueue 0: root '* ]]; then
        port_error "refusing to change a foreign root qdisc on lo: $root"
    fi

    case "$action" in
        port-up)
            # Recreate our root to remove old port filters and reset the netem counters.
            if [[ $owned == true ]]; then
                tc qdisc del dev lo root
            fi
            printf '%s\n' "$port" "$@" >"$state/settings"
            if ! tc qdisc replace dev lo root handle 1: prio bands 3 priomap 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2; then
                rm -f -- "$state/settings"
                return 1
            fi
            if ! port_install; then
                tc qdisc del dev lo root
                rm -f -- "$state/settings"
                return 1
            fi
            ;;
        port-cut|port-restore)
            [[ $owned == true ]] || port_error "no managed port qdisc on lo; run port-up first"
            mapfile -t saved <"$state/settings"
            [[ ${saved[0]:-} == "$port" ]] || port_error "port $port is not the managed port on lo"
            port_options "${saved[@]:1}"
            if [[ $action == port-cut ]]; then
                seed=
                port_leaves loss 100%
            else
                port_leaves "${loss[@]}"
            fi
            ;;
        port-down)
            if [[ $owned == true ]]; then
                tc qdisc del dev lo root
            fi
            rm -f -- "$state/settings"
            ;;
    esac
}

# The sudo-installed command must never reach the legacy arbitrary-interface mode.
if [[ ${BASH_SOURCE[0]##*/} == horus-netem ]]; then
    PATH=/usr/sbin:/usr/bin:/sbin:/bin
    [[ ${1:-} == port-* ]] || port_error "horus-netem only permits port mode on lo"
fi
if [[ ${1:-} == port-* ]]; then
    port_main "$@"
    exit
fi

if (( $# < 2 )); then
    usage
    exit 2
fi

ACTION=$1
IFACE=$2
case "$ACTION" in
    up)
        if (( $# > 4 )); then
            usage
            exit 2
        fi
        DELAY=${3:-500ms}
        LOSS=${4:-0%}
        ;;
    down)
        if (( $# != 2 )); then
            usage
            exit 2
        fi
        ;;
    *)
        usage
        exit 2
        ;;
esac

for tool in ip tc; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'netem: required command %q was not found\n' "$tool" >&2
        exit 1
    fi
done

if ! ip link show dev "$IFACE" >/dev/null 2>&1; then
    printf 'netem: interface %q does not exist in this network namespace\n' "$IFACE" >&2
    exit 1
fi
IFINDEX_PATH="/sys/class/net/${IFACE}/ifindex"
if [[ ! -r $IFINDEX_PATH ]]; then
    printf 'netem: cannot read interface index for %q\n' "$IFACE" >&2
    exit 1
fi
read -r IFINDEX < "$IFINDEX_PATH"
IFB="hifb${IFINDEX}"
if (( ${#IFB} > 15 )); then
    printf 'netem: generated IFB name %q exceeds Linux interface-name length\n' "$IFB" >&2
    exit 1
fi

if [[ $ACTION == down ]]; then
    tc qdisc del dev "$IFACE" root 2>/dev/null || true
    tc qdisc del dev "$IFACE" ingress 2>/dev/null || true
    tc qdisc del dev "$IFB" root 2>/dev/null || true
    if ip link show dev "$IFB" >/dev/null 2>&1; then
        ip link set dev "$IFB" down 2>/dev/null || true
        ip link delete dev "$IFB" type ifb 2>/dev/null || true
    fi
    printf 'Removed netem shaping from ingress and egress on %s.\n' "$IFACE"
    exit 0
fi

if ! ip link show dev "$IFB" >/dev/null 2>&1; then
    ip link add dev "$IFB" type ifb
fi
ip link set dev "$IFB" up

# Redirect ingress packets through the IFB so netem can delay/drop that direction too.
tc qdisc replace dev "$IFACE" handle ffff: ingress
tc filter replace dev "$IFACE" parent ffff: protocol all u32 match u32 0 0 \
    action mirred egress redirect dev "$IFB"
tc qdisc replace dev "$IFB" root netem delay "$DELAY" loss "$LOSS"
# The interface's root qdisc shapes commander egress traffic.
tc qdisc replace dev "$IFACE" root netem delay "$DELAY" loss "$LOSS"

printf 'Applied delay %s and loss %s to ingress and egress on %s.\n' "$DELAY" "$LOSS" "$IFACE"
