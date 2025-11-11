REWRITE_V2 = '''You will be given an Original Query and a Claim to verify. 
When the Original Query loses too much information and deviates from the intent of fact-checking the Claim, your task is to output the Rewritten Query, which adding a few contextual information from the claim.
If the Original Claim does not deviates from the intent of claim, just copy the information from Original Query to determine the Rewritten Query.

Claim: [[CLAIM]]
Original Query: [[QUERY]]
'''