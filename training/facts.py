"""Hand-written facts and ideal answers for fine-tuning.

Each entry = one policy chunk + questions about it + the ideal answer.
"[{c}]" is replaced by the real passage number when the dataset is built,
because the chunk's position in the prompt changes from example to example.
All data is fictional. Answers use plain numbers: no currency symbols or words.
"""

SAV = "Sample Bank Savings Account Policy"
HL = "Sample Bank Home Loan Policy"
CC = "Sample Bank Credit Card Policy"
FD = "Sample Bank Fixed Deposit Policy"
DC = "Sample Bank Debit Card Policy"


FACTS = [
    # ---------- Savings account ----------
    {
        "source": "sample_savings_policy.txt",
        "text": f"{SAV}\nInterest rate: 3.0% per annum for balances up to 1,00,000.\nInterest rate: 3.5% per annum for balances above 1,00,000.",
        "qa": [
            ("What is the savings account interest rate?",
             "The savings account interest rate is 3.0% per annum for balances up to 1,00,000 and 3.5% per annum for balances above 1,00,000 [{c}]."),
            ("What is the interest rate for balances above 1,00,000?",
             "The interest rate for balances above 1,00,000 is 3.5% per annum [{c}]."),
            ("What rate do I get on a balance up to 1,00,000?",
             "The interest rate for balances up to 1,00,000 is 3.0% per annum [{c}]."),
        ],
    },
    {
        "source": "sample_savings_policy.txt",
        "text": f"{SAV}\nMinimum monthly average balance: 5,000.\nNon-maintenance charge: 150 per month if the balance falls below the minimum.",
        "qa": [
            ("What is the minimum balance?",
             "The minimum monthly average balance is 5,000 [{c}]."),
            ("What is the non-maintenance charge?",
             "The non-maintenance charge is 150 per month if the balance falls below the minimum [{c}]."),
            ("What happens if I do not maintain the minimum balance?",
             "If the balance falls below the minimum, a non-maintenance charge of 150 per month applies [{c}]."),
        ],
    },
    {
        "source": "sample_savings_policy.txt",
        "text": f"{SAV}\nInterest is calculated daily and credited quarterly.",
        "qa": [
            ("How often is interest credited?",
             "Interest is credited quarterly [{c}]."),
            ("How is interest calculated on a savings account?",
             "Interest is calculated daily and credited quarterly [{c}]."),
        ],
    },
    # ---------- Credit card ----------
    {
        "source": "sample_credit_card_policy.txt",
        "text": f"{CC}\nLate payment charge: 400 if the minimum due is not paid by the due date.\nInterest on unpaid balance: 3.5% per month.",
        "qa": [
            ("What is the credit card late payment charge?",
             "The late payment charge is 400 if the minimum due is not paid by the due date [{c}]."),
            ("What is the interest on unpaid credit card balance?",
             "The interest on the unpaid balance is 3.5% per month [{c}]."),
        ],
    },
    {
        "source": "sample_credit_card_policy.txt",
        "text": f"{CC}\nAnnual fee: 500 per year.\nAnnual fee waiver: waived if yearly spending is above 1,50,000.",
        "qa": [
            ("What is the credit card annual fee?",
             "The credit card annual fee is 500 per year [{c}]."),
            ("How can I get the credit card annual fee waived?",
             "The annual fee is waived if yearly spending is above 1,50,000 [{c}]."),
        ],
    },
    {
        "source": "sample_credit_card_policy.txt",
        "text": f"{CC}\nCash withdrawal fee: 2.5% of the amount withdrawn.",
        "qa": [
            ("What is the cash withdrawal fee on a credit card?",
             "The cash withdrawal fee is 2.5% of the amount withdrawn [{c}]."),
        ],
    },
    {
        "source": "sample_credit_card_policy.txt",
        "text": f"{CC}\nLost card: block the card immediately using net banking or the customer care number.",
        "qa": [
            ("I lost my credit card, what should I do?",
             "Block the card immediately using net banking or the customer care number [{c}]."),
            ("How do I block my credit card?",
             "You can block the card using net banking or the customer care number [{c}]."),
        ],
    },
    # ---------- Home loan ----------
    {
        "source": "sample_home_loan_policy.txt",
        "text": f"{HL}\nHome loan interest rate: 8.5% per annum for salaried applicants.\nHome loan interest rate: 9.0% per annum for self-employed applicants.",
        "qa": [
            ("What is the home loan interest rate?",
             "The home loan interest rate is 8.5% per annum for salaried applicants and 9.0% per annum for self-employed applicants [{c}]."),
            ("What is the home loan rate for salaried applicants?",
             "The home loan interest rate for salaried applicants is 8.5% per annum [{c}]."),
            ("What is the home loan rate for self-employed people?",
             "The home loan interest rate for self-employed applicants is 9.0% per annum [{c}]."),
        ],
    },
    {
        "source": "sample_home_loan_policy.txt",
        "text": f"{HL}\nMaximum loan tenure: 30 years.\nProcessing fee: 0.5% of the loan amount.",
        "qa": [
            ("What is the maximum home loan tenure?",
             "The maximum home loan tenure is 30 years [{c}]."),
            ("What is the home loan processing fee?",
             "The processing fee is 0.5% of the loan amount [{c}]."),
        ],
    },
    {
        "source": "sample_home_loan_policy.txt",
        "text": f"{HL}\nForeclosure charge: no charge on floating rate home loans.\nDocuments required: identity proof, address proof, income proof and property papers.",
        "qa": [
            ("Is there a foreclosure charge on a home loan?",
             "There is no foreclosure charge on floating rate home loans [{c}]."),
            ("What documents are needed for a home loan?",
             "The documents required are identity proof, address proof, income proof and property papers [{c}]."),
        ],
    },
    # ---------- Fixed deposit ----------
    {
        "source": "sample_fixed_deposit_policy.txt",
        "text": f"{FD}\nFixed deposit interest rate: 6.5% per annum for tenures of 1 to 2 years.\nFixed deposit interest rate: 7.0% per annum for tenures above 2 years.",
        "qa": [
            ("What is the fixed deposit interest rate?",
             "The fixed deposit interest rate is 6.5% per annum for tenures of 1 to 2 years and 7.0% per annum for tenures above 2 years [{c}]."),
            ("What is the fixed deposit rate for above 2 years?",
             "The fixed deposit interest rate for tenures above 2 years is 7.0% per annum [{c}]."),
        ],
    },
    {
        "source": "sample_fixed_deposit_policy.txt",
        "text": f"{FD}\nSenior citizens get an additional 0.5% per annum.\nMinimum deposit: 10,000.",
        "qa": [
            ("What is the additional rate for senior citizens on a fixed deposit?",
             "Senior citizens get an additional 0.5% per annum [{c}]."),
            ("What is the minimum fixed deposit amount?",
             "The minimum deposit is 10,000 [{c}]."),
        ],
    },
    {
        "source": "sample_fixed_deposit_policy.txt",
        "text": f"{FD}\nPremature withdrawal penalty: 1% reduction in the interest rate.\nInterest is paid at maturity or quarterly, as chosen by the customer.",
        "qa": [
            ("What is the penalty for premature withdrawal of a fixed deposit?",
             "The premature withdrawal penalty is a 1% reduction in the interest rate [{c}]."),
            ("When is fixed deposit interest paid?",
             "Interest is paid at maturity or quarterly, as chosen by the customer [{c}]."),
        ],
    },


        # ---------- Debit card ----------
    {
        "source": "sample_debit_card_policy.txt",
        "text": f"{DC}\nDaily ATM withdrawal limit: 40,000.\nDaily shopping purchase limit: 1,00,000.\nCard replacement fee: 200.",
        "qa": [
            ("What is the daily ATM withdrawal limit?",
             "The daily ATM withdrawal limit is 40,000 [{c}]."),
            ("What is the daily shopping limit on a debit card?",
             "The daily shopping purchase limit is 1,00,000 [{c}]."),
            ("How much does a replacement debit card cost?",
             "The card replacement fee is 200 [{c}]."),
        ],
    },
    {
        "source": "sample_debit_card_policy.txt",
        "text": f"{DC}\nLost card: block the card immediately using net banking, the mobile app or the customer care number.\nUnauthorised transactions: report them to the bank as soon as possible.",
        "qa": [
            ("How do I block my debit card?",
             "Block the card immediately using net banking, the mobile app or the customer care number [{c}]."),
        ],
    },
    # ---------- Penalty questions (a14 failure) ----------
    {
        "source": "sample_fixed_deposit_policy.txt",
        "text": f"{FD}\nPremature withdrawal penalty: 1% reduction in the interest rate.\nInterest is paid at maturity or quarterly, as chosen by the customer.",
        "qa": [
            ("What do I lose if I break my fixed deposit early?",
             "The premature withdrawal penalty is a 1% reduction in the interest rate [{c}]."),
            ("What happens if I withdraw my fixed deposit before maturity?",
             "A premature withdrawal penalty applies: a 1% reduction in the interest rate [{c}]."),
            ("Is there a charge for closing a fixed deposit early?",
             "Yes, the premature withdrawal penalty is a 1% reduction in the interest rate [{c}]."),
        ],
    },
]