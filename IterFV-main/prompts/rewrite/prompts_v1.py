REWRITE_V1 = '''You will be given an Original Query and a Claim to verify. 
When the Original Query loses too much information and deviates from the intent of fact-checking the Claim, your task is to output the Rewritten Query, which adding a few contextual information from the claim.
If the Original Claim does not deviates from the intent of claim, just copy the information from Original Query to determine the Rewritten Query.
Bad examples: Original Query lose too much information.
Good examples: Original Query do not lose information, just copy the Original Query.
The Rewritten Query are NOT ALLOWED TO DELETE information from the Original Query.

# Bad examples
Claim: Arthur Noss was a gunner for the commader during the two European theatre battles Battle of Britain and the Battle of Malta in WWII.
Original Query: Who was Arthur Noss?
Rewritten Query: Was Arthur Noss the commander's gunner during the Battle of Britain?

Claim: David Knox is the former Chief Executive Officer and Managing Director of a company owned predominantly by nationals of Australia.
Original Query: What is the nationality of the company's owners?
Rewritten Query: What is the nationality of the owner of Santos Limited?

Claim: Hawaii v. Office of Hawaiian Affairs, 556 U.S. 163 (2009), was U.S. case about the former crown lands of the Hawaiian monarchy, the Court, in an opinion by Samuel Anthony Alito Jr. an Associate Justice of the Supreme Court of the United States who served on the court since January 31, 2006.
Original Query: What is the name of the case?
Rewritten Query: What is the nationality of the owner of Santos Limited?

# Good examples
Claim: No One's Gonna Love You appeared in the Ruben Fleischer film Zombieland.
Original Query: Did the song \"No One's Gonna Love You\" appear in the film Zombieland?
Rewritten Query: Did the song \"No One's Gonna Love You\" appear in the film Zombieland?

Claim: Eatza Pizza and Your Pie were not founded in the same state.
Original Query: In which state was Eatza Pizza founded?
Rewritten Query: In which state was Eatza Pizza founded?

Claim: Carnegie Hall Tower is located in the same city as Staten Island.
Original Query: Where is Carnegie Hall Tower located?
Rewritten Query: Where is Carnegie Hall Tower located?

Claim: Charles IX was the king of Sweden during the Battle of Kirchholm in 1761.
Original Query: Was Charles IX the king of Sweden during the Battle of Kirchholm in 1761?
Rewritten Query: Was Charles IX the king of Sweden during the Battle of Kirchholm in 1761?

Claim: [[CLAIM]]
Original Query: [[QUERY]]
'''