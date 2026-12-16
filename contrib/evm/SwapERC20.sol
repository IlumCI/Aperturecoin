// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title The token side of one cross-chain swap.
/// @notice The depositor locks `amount` of `token` here against
/// sha256(secret). The receiver - fixed at deployment, so a claim cannot be
/// front-run into another account - takes the tokens by revealing the secret,
/// or the depositor takes them back after `timeout`. The SCIENCE side of the
/// swap is the chain's HTLC (aperture_sdk/htlc.py), and the two share one
/// secret and one hash function: sha256, the precompile, which the chain's
/// OP_SHA256 also computes.
///
/// There is no selector: the contract is ours, and the two calls after
/// deployment are a one-byte opcode in the fallback (0x02 claim with the
/// secret, 0x03 refund), so the off-chain tooling needs no keccak.
interface IERC20 {
    function transfer(address to, uint256 amount) external returns (bool);
    function transferFrom(address from, address to, uint256 amount) external returns (bool);
}

contract SwapERC20 {
    address public immutable depositor;
    address public immutable receiver;
    IERC20 public immutable token;
    uint256 public immutable amount;
    uint256 public immutable timeout;
    bytes32 public immutable secretHash;
    bool public inited;
    bool public done;

    constructor(address token_, address receiver_, uint256 amount_, uint256 timeout_, bytes32 secretHash_) {
        require(token_ != address(0) && receiver_ != address(0), "zero address");
        require(amount_ > 0, "no amount");
        require(secretHash_ != bytes32(0), "zero hash");
        depositor = msg.sender;
        receiver = receiver_;
        token = IERC20(token_);
        amount = amount_;
        timeout = timeout_;
        secretHash = secretHash_;
    }

    fallback(bytes calldata data) external returns (bytes memory) {
        // 0x01 deposits (the constructor only fixes the terms: the depositor
        // approves this address after it exists), 0x02 claims, 0x03 refunds.
        if (data.length == 1 && uint8(data[0]) == 0x01) {
            require(!inited, "inited");
            inited = true;
            require(token.transferFrom(depositor, address(this), amount), "deposit failed");
            return "";
        }
        if (data.length == 33 && uint8(data[0]) == 0x02) {
            return _claim(bytes32(data[1:]));
        }
        if (data.length == 1 && uint8(data[0]) == 0x03) {
            return _refund();
        }
        revert("bad call");
    }

    function _claim(bytes32 secret) private returns (bytes memory) {
        require(inited && !done, "done");
        require(sha256(abi.encodePacked(secret)) == secretHash, "wrong secret");
        done = true;
        require(token.transfer(receiver, amount), "transfer failed");
        return "";
    }

    function _refund() private returns (bytes memory) {
        require(inited && !done, "done");
        require(block.timestamp >= timeout, "too early");
        done = true;
        require(token.transfer(depositor, amount), "transfer failed");
        return "";
    }
}
