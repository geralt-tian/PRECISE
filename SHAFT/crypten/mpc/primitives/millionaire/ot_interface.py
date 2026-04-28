#!/usr/bin/env python3

# OT Protocol Interface for Millionaire Comparison
# Users need to implement this interface

from abc import ABC, abstractmethod
from typing import Optional
import torch


class OTProtocol(ABC):
    """OTprotocoltext

    text.
    textmodulepassed get_ot_protocol() text.
    """

    @abstractmethod
    def one_out_of_n_ot(
        self,
        sender_messages: torch.Tensor,
        receiver_choice: int,
        N: int,
        msg_bits: int,
        is_sender: bool
    ) -> torch.Tensor:
        """
        text 1-out-of-N OT

        Args:
            sender_messages: SendertextNtext,shape=(N,) text (N, msg_bits)
            receiver_choice: Receivertext,text[0, N)text
            N: text (text 2^radix_base, text16)
            msg_bits: textbittext (1text2)
            is_sender: True=ALICE(sender), False=BOB(receiver)

        Returns:
            textSender: returnrandommask
            textReceiver: returntext
        """
        pass

    @abstractmethod
    def batch_one_out_of_n_ot(
        self,
        sender_messages: Optional[torch.Tensor],
        receiver_choices: Optional[torch.Tensor],
        N: int,
        msg_bits: int,
        is_sender: bool
    ) -> torch.Tensor:
        """
        text 1-out-of-N OT

        Args:
            sender_messages: Sendertext,shape=(batch, N) text None
            receiver_choices: Receivertext,shape=(batch,) text None
            N: textOTtext
            msg_bits: textbittext
            is_sender: True=ALICE(sender), False=BOB(receiver)

        Returns:
            shape=(batch,) textresult
        """
        pass

    @abstractmethod
    def bit_and(
        self,
        x_share: torch.Tensor,
        y_share: torch.Tensor,
        bitwidth: int = 1
    ) -> torch.Tensor:
        """
        textbittext AND text

        cryptentextbeaver.ANDtext64bitcommunication,textbittext.

        Args:
            x_share: xtext,shape=(...)
            y_share: ytext,shape=(...)
            bitwidth: textbittext (text1bit)

        Returns:
            (x AND y) text
        """
        pass

    @abstractmethod
    def batch_bit_and(
        self,
        x_shares: torch.Tensor,
        y_shares: torch.Tensor,
        bitwidth: int = 1
    ) -> torch.Tensor:
        """
        textbittext AND text

        Args:
            x_shares: xtext,shape=(batch, ...)
            y_shares: ytext,shape=(batch, ...)
            bitwidth: textbittext

        Returns:
            textANDresult,shape=(batch, ...)
        """
        pass


# textOTtext
_ot_instance: Optional[OTProtocol] = None


def register_ot_protocol(ot: OTProtocol):
    """textOTprotocoltext

    Args:
        ot: OTProtocoltext
    """
    global _ot_instance
    if not isinstance(ot, OTProtocol):
        raise TypeError("ottextOTProtocoltext")
    _ot_instance = ot


def get_ot_protocol() -> OTProtocol:
    """textOTprotocol

    Returns:
        textOTProtocoltext

    Raises:
        RuntimeError: textOTprotocoltext
    """
    if _ot_instance is None:
        raise RuntimeError("OTprotocoltext,text register_ot_protocol()")
    return _ot_instance


def is_ot_registered() -> bool:
    """textOTprotocoltext"""
    return _ot_instance is not None
