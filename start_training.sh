#!/bin/bash
# start_training.sh - 启动后台训练脚本

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="$SCRIPT_DIR/run_model_train.py"
LOG_DIR="/home/chen/projects/training_logs"

# 创建日志目录
mkdir -p "$LOG_DIR"

# 函数：显示帮助
show_help() {
    cat << EOF
用法: $0 [选项]

选项:
    start       在后台启动训练（默认）
    test        测试配置是否正确
    dry-run     显示将要执行的命令（不实际执行）
    status      查看训练状态
    stop        停止训练
    logs        查看实时日志
    restart     重启训练
    help        显示此帮助信息

示例:
    $0 test     # 测试配置
    $0 dry-run  # 查看将要执行的命令
    $0 start    # 后台启动训练
    $0 status   # 查看状态
    $0 logs     # 查看日志
    $0 stop     # 停止训练
EOF
}

# 函数：测试配置
test_config() {
    echo "🔍 测试训练配置..."
    python3 "$TRAIN_SCRIPT" test
}

# 函数：干运行
dry_run() {
    echo "🔍 干运行模式..."
    python3 "$TRAIN_SCRIPT" dry-run
}

# 函数：启动训练
# 函数：启动训练
start_training() {
    echo "🚀 正在启动后台训练..."
    
    # 先测试配置
    echo "🔍 检查配置..."
    if ! python3 "$TRAIN_SCRIPT" test; then
        echo "❌ 配置测试失败，请先修复配置问题"
        return 1
    fi
    
    # 检查是否已经在运行
    if [ -f "$LOG_DIR/training.pid" ]; then
        local pid=$(cat "$LOG_DIR/training.pid")
        if kill -0 "$pid" 2>/dev/null; then
            echo "❌ 训练已经在运行中 (PID: $pid)"
            echo "   使用 '$0 status' 查看状态"
            echo "   使用 '$0 stop' 停止当前训练"
            return 1
        else
            echo "⚠️  发现僵尸PID文件，正在清理..."
            rm -f "$LOG_DIR/training.pid"
        fi
    fi
    
    # 使用 nohup 在后台运行
    nohup python3 "$TRAIN_SCRIPT" > "$LOG_DIR/nohup.out" 2>&1 &
    local pid=$!
    
    # 等待一小段时间确保进程启动
    sleep 2
    
    if kill -0 "$pid" 2>/dev/null; then
        echo "✅ 训练已启动 (PID: $pid)"
        echo "📁 日志目录: $LOG_DIR"
        echo "📄 实时日志: tail -f $LOG_DIR/nohup.out"
        echo "🔍 查看状态: $0 status"
    else
        echo "❌ 训练启动失败"
        echo "📄 查看错误: cat $LOG_DIR/nohup.out"
        return 1
    fi
}

# 函数：查看状态
show_status() {
    python3 "$TRAIN_SCRIPT" status
}

# 函数：停止训练
stop_training() {
    if [ -f "$LOG_DIR/training.pid" ]; then
        local pid=$(cat "$LOG_DIR/training.pid")
        if kill -0 "$pid" 2>/dev/null; then
            echo "🛑 正在停止训练进程 (PID: $pid)..."
            kill -TERM "$pid"
            
            # 等待进程优雅退出
            local count=0
            while kill -0 "$pid" 2>/dev/null && [ $count -lt 10 ]; do
                sleep 1
                count=$((count + 1))
                echo -n "."
            done
            echo
            
            if kill -0 "$pid" 2>/dev/null; then
                echo "⚠️  进程未响应，强制终止..."
                kill -KILL "$pid"
                sleep 1
            fi
            
            if kill -0 "$pid" 2>/dev/null; then
                echo "❌ 无法停止进程"
                return 1
            else
                echo "✅ 训练已停止"
                rm -f "$LOG_DIR/training.pid"
            fi
        else
            echo "❌ 进程不存在，清理PID文件"
            rm -f "$LOG_DIR/training.pid"
        fi
    else
        echo "❌ 没有运行中的训练进程"
    fi
}

# 函数：查看日志
show_logs() {
    if [ -f "$LOG_DIR/nohup.out" ]; then
        echo "📄 实时日志 (按 Ctrl+C 退出):"
        tail -f "$LOG_DIR/nohup.out"
    else
        echo "❌ 日志文件不存在"
        
        # 显示最新的日志文件
        local latest_log=$(ls -t "$LOG_DIR"/training_main_*.log 2>/dev/null | head -1)
        if [ -n "$latest_log" ]; then
            echo "📄 最新主日志: $latest_log"
            echo "使用以下命令查看:"
            echo "tail -f \"$latest_log\""
        fi
    fi
}

# 函数：重启训练
restart_training() {
    echo "🔄 重启训练..."
    stop_training
    sleep 2
    start_training
}

# 主逻辑
case "${1:-start}" in
    "test")
        test_config
        ;;
    "dry-run")
        dry_run
        ;;
    "start")
        start_training
        ;;
    "status")
        show_status
        ;;
    "stop")
        stop_training
        ;;
    "logs")
        show_logs
        ;;
    "restart")
        restart_training
        ;;
    "help"|"-h"|"--help")
        show_help
        ;;
    *)
        echo "❌ 未知选项: $1"
        show_help
        exit 1
        ;;
esac