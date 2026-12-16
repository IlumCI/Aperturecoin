// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Test} from "forge-std/Test.sol";
import {SwapERC20} from "../SwapERC20.sol";

/// A minimal ERC-20 for the test: balances, approve and transferFrom.
contract MockToken {
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    function mint(address to, uint256 amount) external {
        balanceOf[to] += amount;
    }

    function approve(address spender, uint256 amount) external returns (bool) {
        allowance[msg.sender][spender] = amount;
        return true;
    }

    function transfer(address to, uint256 amount) external returns (bool) {
        require(balanceOf[msg.sender] >= amount, "balance");
        balanceOf[msg.sender] -= amount;
        balanceOf[to] += amount;
        return true;
    }

    function transferFrom(address from, address to, uint256 amount) external returns (bool) {
        require(balanceOf[from] >= amount, "balance");
        require(allowance[from][msg.sender] >= amount, "allowance");
        allowance[from][msg.sender] -= amount;
        balanceOf[from] -= amount;
        balanceOf[to] += amount;
        return true;
    }
}

contract SwapERC20Test is Test {
    MockToken token;
    address depositor = address(0xA11CE);
    address receiver = address(0xB0B);
    bytes32 secret;
    bytes32 secretHash;
    SwapERC20 swap;

    function setUp() public {
        token = new MockToken();
        token.mint(depositor, 1000);
        secret = keccak256("the secret");
        secretHash = sha256(abi.encodePacked(secret));
        // The swap is deployed by the depositor, who then approves it and
        // deposits - the constructor only fixes the terms.
        vm.startPrank(depositor);
        swap = new SwapERC20(address(token), receiver, 100, uint64(block.timestamp + 3600), secretHash);
        token.approve(address(swap), 1000);
        (bool ok,) = address(swap).call(abi.encodePacked(uint8(1)));
        assertTrue(ok);
        vm.stopPrank();
    }

    function test_the_deposit() public {
        assertEq(token.balanceOf(address(swap)), 100);
        assertEq(swap.depositor(), depositor);
        assertEq(swap.receiver(), receiver);
    }

    function test_a_wrong_secret_is_refused() public {
        vm.expectRevert(bytes("wrong secret"));
        address(swap).call(abi.encodePacked(uint8(2), keccak256("not it")));
    }

    function test_the_claim_pays_the_fixed_receiver() public {
        (bool ok,) = address(swap).call(abi.encodePacked(uint8(2), secret));
        assertTrue(ok);
        assertEq(token.balanceOf(receiver), 100);
        assertTrue(swap.done());
        // Once only.
        (ok,) = address(swap).call(abi.encodePacked(uint8(2), secret));
        assertFalse(ok);
    }

    function test_the_refund_waits_for_the_timeout() public {
        (bool ok,) = address(swap).call(abi.encodePacked(uint8(3)));
        assertFalse(ok);
        vm.warp(block.timestamp + 3600);
        (ok,) = address(swap).call(abi.encodePacked(uint8(3)));
        assertTrue(ok);
        assertEq(token.balanceOf(depositor), 1000);
    }

    function test_a_claimed_swap_cannot_refund() public {
        (bool ok,) = address(swap).call(abi.encodePacked(uint8(2), secret));
        assertTrue(ok);
        vm.warp(block.timestamp + 3600);
        (ok,) = address(swap).call(abi.encodePacked(uint8(3)));
        assertFalse(ok);
    }
}
