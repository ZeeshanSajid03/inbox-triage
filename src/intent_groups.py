"""
Groups the 77 Banking77 intents into 6 simple categories
and gives each category a priority level.

Priority is a business rule, not something the dataset provides.
We will explain this clearly in the README.
"""

CATEGORY_TO_INTENTS = {
    "fraud_and_security": [
        "compromised_card",
        "lost_or_stolen_card",
        "lost_or_stolen_phone",
        "card_swallowed",
        "card_payment_not_recognised",
        "cash_withdrawal_not_recognised",
        "direct_debit_payment_not_recognised",
    ],
    "card_services": [
        "activate_my_card",
        "card_about_to_expire",
        "card_acceptance",
        "card_arrival",
        "card_delivery_estimate",
        "card_linking",
        "card_not_working",
        "change_pin",
        "contactless_not_working",
        "disposable_card_limits",
        "get_disposable_virtual_card",
        "get_physical_card",
        "getting_spare_card",
        "getting_virtual_card",
        "order_physical_card",
        "pin_blocked",
        "virtual_card_not_working",
        "visa_or_mastercard",
        "apple_pay_or_google_pay",
        "supported_cards_and_currencies",
        "atm_support",
    ],
    "payments_and_charges": [
        "card_payment_fee_charged",
        "card_payment_wrong_exchange_rate",
        "cash_withdrawal_charge",
        "declined_card_payment",
        "declined_cash_withdrawal",
        "exchange_charge",
        "extra_charge_on_statement",
        "pending_card_payment",
        "pending_cash_withdrawal",
        "refund_not_showing_up",
        "request_refund",
        "reverted_card_payment",
        "transaction_charged_twice",
        "wrong_amount_of_cash_received",
        "wrong_exchange_rate_for_cash_withdrawal",
        "exchange_rate",
        "exchange_via_app",
    ],
    "transfers": [
        "balance_not_updated_after_bank_transfer",
        "balance_not_updated_after_cheque_or_cash_deposit",
        "beneficiary_not_allowed",
        "cancel_transfer",
        "declined_transfer",
        "failed_transfer",
        "pending_transfer",
        "receiving_money",
        "transfer_fee_charged",
        "transfer_into_account",
        "transfer_not_received_by_recipient",
        "transfer_timing",
    ],
    "top_ups": [
        "automatic_top_up",
        "pending_top_up",
        "top_up_by_bank_transfer_charge",
        "top_up_by_card_charge",
        "top_up_by_cash_or_cheque",
        "top_up_failed",
        "top_up_limits",
        "top_up_reverted",
        "topping_up_by_card",
        "verify_top_up",
    ],
    "account_and_identity": [
        "age_limit",
        "edit_personal_details",
        "passcode_forgotten",
        "terminate_account",
        "unable_to_verify_identity",
        "verify_my_identity",
        "verify_source_of_funds",
        "why_verify_identity",
        "country_support",
        "fiat_currency_support",
    ],
}

CATEGORY_TO_PRIORITY = {
    "fraud_and_security": "high",
    "payments_and_charges": "medium",
    "transfers": "medium",
    "top_ups": "medium",
    "card_services": "low",
    "account_and_identity": "low",
}


def normalize_intent(name: str) -> str:
    """Make intent names consistent: lowercase, no spaces, no question marks."""
    return name.strip().lower().replace("?", "").replace(" ", "_")


def build_intent_to_category() -> dict:
    """Return a dictionary like {'lost_or_stolen_card': 'fraud_and_security', ...}"""
    mapping = {}
    for category, intents in CATEGORY_TO_INTENTS.items():
        for intent in intents:
            mapping[normalize_intent(intent)] = category
    return mapping